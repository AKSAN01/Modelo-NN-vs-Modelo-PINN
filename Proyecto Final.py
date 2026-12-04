
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from torch.func import jvp

# Precisión doble (float64) para mayor estabilidad numérica, especialmente con L-BFGS
torch.set_default_dtype(torch.float64)

# ---------- Parámetros del sistema: Contaminación y Oxígeno Disuelto ----------
kd = 0.8        # Tasa de degradación [1/día]
ka = 0.3        # Tasa de reoxigenación [1/día]
al = 0.5        # Coeficiente de consumo de oxígeno [-]
Os = 9.0        # Oxígeno de saturación [mg/L]
K  = 2.0        # Constante de saturación [mg/L]

# Entrada q(t): transición suave tipo escalón de Q0 a Q1 en t = TS
Q0, Q1 = 0.5, 2.0   # [mg/L/día]
TS, W  = 28.0, 0.5  # Instante y ancho de la transición [días]

X0 = np.array([3.0, 8.0])  # Condición inicial: [C(0), O(0)] [mg/L]
T  = 40.0                  # Horizonte total [días] (datos en [0, 20], extrap. en (20, 40])
SEED  = 42                 # Semilla fija para el ruido de los datos
NOISE = 0.02               # Desviación del ruido gaussiano (2% de la amplitud)

def q_np(t):
    """Entrada externa q(t) en versión NumPy."""
    return Q0 + (Q1 - Q0) * 0.5 * (1.0 + np.tanh((t - TS) / W))

def f_np(t, s):
    """Lado derecho de la EDO: [dC/dt, dO/dt]."""
    C, O = s
    g = (C / (K + C)) * O
    return [q_np(t) - kd * g, ka * (Os - O) - al * g]

# Solución de referencia con Runge-Kutta adaptativo (rtol = 1e-8)
sol = solve_ivp(f_np, [0, T], X0, rtol=1e-8, atol=1e-10, dense_output=True, max_step=0.1)
t_ref = np.linspace(0, T, 3000)
x_ref = sol.sol(t_ref)

# Amplitud A_k = max - min y mínimo MU_k para escalar los estados a [0, 1]
A  = x_ref.max(1) - x_ref.min(1)
MU = x_ref.min(1)
print(f"T = {T} días | Amplitudes (A_C, A_O): {A.round(3)}")

def make_data(N):
    """Genera N datos equiespaciados en [0, T/2] con ruido gaussiano de 0.02 * A_k."""
    rng = np.random.default_rng(SEED)
    t_i = np.linspace(0, T / 2, N)
    x_i = sol.sol(t_i).T
    x_noisy = x_i + rng.normal(0.0, NOISE * A, size=x_i.shape)
    return t_i, x_noisy

# Tensores para el escalado: x = MU + A * u,  t = T * tau (con tau en [0, 1])
A_t  = torch.tensor(A)
MU_t = torch.tensor(MU)
U0   = torch.tensor((X0 - MU) / A)  # Condición inicial escalada

def q_t(t):
    """Entrada externa q(t) en versión PyTorch (diferenciable)."""
    return Q0 + (Q1 - Q0) * 0.5 * (1.0 + torch.tanh((t - TS) / W))

def f_scaled(u, tau):
    """
    EDO en variables escaladas: du/dtau = (T / A) * f(x, t).
    Escalar el tiempo a [0, 1] y los estados a ~[0, 1] evita gradientes
    mal condicionados durante el entrenamiento de la red.
    """
    x = MU_t + A_t * u
    C, O = x[:, 0], x[:, 1]
    g = (C / (K + C)) * O
    fx = torch.stack([q_t(T * tau[:, 0]) - kd * g,
                      ka * (Os - O) - al * g], dim=1)
    return T * fx / A_t

class MLP(nn.Module):
    """Red neuronal totalmente conectada (4 capas ocultas de 64 neuronas, tanh)."""
    def __init__(self, width=64, depth=4):
        super().__init__()
        layers, d = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

        # Inicialización Xavier normal para activaciones tanh
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, tau):
        return self.net(tau)

def loss_data(model, tau_i, u_obs, lam0):
    """Pérdida de datos ruidosos + condición inicial exacta (peso lam0)."""
    l_obs = ((model(tau_i) - u_obs) ** 2).sum(1).mean()
    l_ic  = ((model(torch.zeros(1, 1)) - U0) ** 2).sum()
    return l_obs + lam0 * l_ic

def loss_residual(model, tau_c):
    """
    Residuo físico de la EDO en los puntos de colocación tau_c.
    Usa diferenciación automática en modo directo (jvp) para obtener
    u(tau) y du/dtau en una sola pasada.
    """
    u, du = jvp(model, (tau_c,), (torch.ones_like(tau_c),))
    res = ((du - f_scaled(u, tau_c)) ** 2).sum(1)
    return res.mean()

def train(kind, N, M=300, colloc="global", lam0=10.0, lamf=0.1,
          epochs=6000, lbfgs_iters=500, lr=1e-3, seed=0, verbose=True):
    """
    Entrena una 'NN' o 'PINN' con idéntica arquitectura, semilla y optimizadores.
    - colloc: 'global' ([0, T]) o 'half' ([0, T/2]).
    """
    # Preparar datos escalados
    t_i, x_obs = make_data(N)
    tau_i = torch.tensor(t_i / T).reshape(-1, 1)
    u_obs = (torch.tensor(x_obs) - MU_t) / A_t

    # Puntos de colocación equiespaciados
    hi = 1.0 if colloc == "global" else 0.5
    tau_c = torch.linspace(0.0, hi, M).reshape(-1, 1)

    # Misma semilla de inicialización para garantizar una comparación justa
    torch.manual_seed(seed)
    model = MLP()

    def total_loss():
        loss = loss_data(model, tau_i, u_obs, lam0)
        if kind == "PINN":
            loss = loss + lamf * loss_residual(model, tau_c)
        return loss

    t0 = time.time()

    # Fase 1: Adam con decaimiento coseno
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.01)
    for ep in range(epochs):
        opt.zero_grad()
        loss = total_loss()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and ep % 1000 == 0:
            print(f"  {kind:4s} N={N:2d} | ep {ep:5d} | loss {loss.item():.3e}", flush=True)

    # Fase 2: Refinamiento con L-BFGS (búsqueda de línea Strong Wolfe)
    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=lbfgs_iters, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe"
    )
    def closure():
        lbfgs.zero_grad()
        loss = total_loss()
        loss.backward()
        return loss

    lbfgs.step(closure)
    elapsed = time.time() - t0
    if verbose:
        print(f"  {kind:4s} N={N:2d} | final loss {total_loss().item():.3e} ({elapsed:.1f}s)", flush=True)
    return model, elapsed

@torch.no_grad()
def predict(model, t):
    """Predice los estados en escala física [mg/L] para un vector de tiempos t."""
    tau = torch.tensor(t / T).reshape(-1, 1)
    return MU + A * model(tau).numpy()

def eps_err(model, lo, hi, L=1000):
    """Error relativo RMSE normalizado por la amplitud A_k en [lo, hi]."""
    t = np.linspace(lo, hi, L)
    pred = predict(model, t)
    ref  = sol.sol(t).T
    return np.sqrt(((pred - ref) ** 2).mean(0)) / A  # [eps_C, eps_O]



t_f = np.linspace(0, T, 1000)
ref = sol.sol(t_f).T
z = t_f > T / 2

print(f"Referencia extrap: C [{ref[z,0].min():.2f}, {ref[z,0].max():.2f}]  "
      f"O [{ref[z,1].min():.2f}, {ref[z,1].max():.2f}]")

for lamf in [0.1, 1.0]:
    mod, tt = train("PINN", 20, lamf=lamf, verbose=False)
    pred = predict(mod, t_f)
    print(f"PINN lamf={lamf:<4} {tt:5.1f}s | interp {eps_err(mod, 0, T/2).round(4)} | "
          f"extrap {eps_err(mod, T/2, T).round(4)} | "
          f"C [{pred[z,0].min():.2f}, {pred[z,0].max():.2f}]  O [{pred[z,1].min():.2f}, {pred[z,1].max():.2f}]",
          flush=True)

mod_nn, tt = train("NN", 20, verbose=False)
pred = predict(mod_nn, t_f)
print(f"NN             {tt:5.1f}s | interp {eps_err(mod_nn, 0, T/2).round(4)} | "
      f"extrap {eps_err(mod_nn, T/2, T).round(4)} | "
      f"C [{pred[z,0].min():.2f}, {pred[z,0].max():.2f}]  O [{pred[z,1].min():.2f}, {pred[z,1].max():.2f}]")

LAMF = 0.1
rows, models, times = [], {}, {}

# 1 y 2. Cantidad de datos: N = 5, 10, 20, 50
for N in [5, 10, 20, 50]:
    nn_m, t_nn = train("NN", N, verbose=False)
    pi_m, t_pi = train("PINN", N, lamf=LAMF, verbose=False)

    for name, mod in [("NN", nn_m), ("PINN", pi_m)]:
        for zona, (lo, hi) in {"interpolación": (0, T/2), "extrapolación": (T/2, T)}.items():
            ec, eo = eps_err(mod, lo, hi)
            rows.append(dict(N=N, modelo=name, zona=zona, eps_C=ec, eps_O=eo))

    if N == 20:
        models = {"NN": nn_m, "PINN global": pi_m}
        times  = {"NN": t_nn, "PINN global": t_pi}
    print(f"N={N:2d} listo (NN: {t_nn:.1f}s, PINN: {t_pi:.1f}s)", flush=True)

# 3. Papel de la colocación: PINN restringida a [0, T/2] (N = 20)
ph_m, t_ph = train("PINN", 20, lamf=LAMF, colloc="half", verbose=False)
models["PINN [0,T/2]"] = ph_m
times["PINN [0,T/2]"]  = t_ph

for zona, (lo, hi) in {"interpolación": (0, T/2), "extrapolación": (T/2, T)}.items():
    ec, eo = eps_err(ph_m, lo, hi)
    rows.append(dict(N=20, modelo="PINN [0,T/2]", zona=zona, eps_C=ec, eps_O=eo))

tabla = pd.DataFrame(rows)
print("\n--- Tabla de errores (epsilon) ---")
print(tabla.pivot_table(index=["N", "modelo"], columns="zona", values=["eps_C", "eps_O"]).round(4))

# 4. Horizonte de predicción sin reentrenar (N = 20)
hor_rows = []
for nombre, mod in models.items():
    for Hn, H in {"T/8": T/8, "T/4": T/4, "T/2": T/2}.items():
        ec, eo = eps_err(mod, T/2, T/2 + H)
        hor_rows.append(dict(modelo=nombre, H=Hn, eps_C=ec, eps_O=eo))

hor = pd.DataFrame(hor_rows)
print("\n--- Horizonte de predicción (N = 20) ---")
print(hor.round(4))

# 5. Tiempos de entrenamiento
print("\nTiempos de entrenamiento (N = 20, segundos):", {k: round(v, 1) for k, v in times.items()})

# Exportar resultados a CSV
tabla.to_csv("errores.csv", index=False)
hor.to_csv("horizonte.csv", index=False)

t_i, x_obs = make_data(20)
t_f = np.linspace(0, T, 1000)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

for k, ylab in enumerate(["Contaminante $C$ (mg/L)", "Oxígeno disuelto $O$ (mg/L)"]):
    ax[k].plot(t_ref, x_ref[k], "k", lw=2, label="Referencia")
    ax[k].plot(t_i, x_obs[:, k], "o", color="gray", ms=4, label="Datos ($N=20$)")
    for nombre, mod in models.items():
        ax[k].plot(t_f, predict(mod, t_f)[:, k], "--", label=nombre)
    ax[k].axvline(T / 2, color="k", ls=":", lw=1)
    ax[k].set_xlabel("Tiempo (días)")
    ax[k].set_ylabel(ylab)
    ax[k].grid(alpha=0.3)

ax[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("predicciones_N20.png", dpi=160)
plt.show()