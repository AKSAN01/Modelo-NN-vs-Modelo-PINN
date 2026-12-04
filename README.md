# NN vs PINN: Sistema de Contaminación y Oxígeno Disuelto

Proyecto final para **Fundamentos de Ciencias de Sistemas**.  
**Autores:** Santiago Vargas (20241020044) y Carlos Sangronis (20241020040).

## Descripción
Comparación entre una Red Neuronal estándar (**NN**) y una Red Neuronal Informada por la Física (**PINN**) para predecir la evolución de un sistema dinámico no lineal de dos estados acoplados: concentración de contaminante $C(t)$ y oxígeno disuelto $O(t)$ (en $\text{mg/L}$).

El sistema se evalúa en $t \in [0, 40]\ \text{días}$ con datos ruidosos ($2\%$ de la amplitud) únicamente en la primera mitad $[0, 20]$ y una entrada externa tipo escalón $q(t)$ en $t_s = 28\ \text{días}$ (zona de extrapolación). Ambas redes comparten arquitectura ($4 \times 64$, $\tanh$), semilla, escalado y optimización (Adam + L-BFGS); la PINN añade el residuo de la EDO calculado por diferenciación automática (`torch.func.jvp`) en $M = 300$ puntos de colocación.

## Contenido del repositorio
- `proyecto_pinn.ipynb`: Cuaderno de Google Colab con la generación de datos, entrenamiento de los modelos, experimentos ($N \in \{5, 10, 20, 50\}$, colocación global vs. $[0, T/2]$, horizonte $H$ y tiempos) y generación de figuras.
- `reporte_pinn.pdf`: Reporte final en LaTeX.
- `errores.csv` / `horizonte.csv`: Resultados numéricos exportados.

## Cómo ejecutar
1. Abrir el cuaderno en **Google Colab** (o en un entorno local con Python 3, `torch`, `scipy`, `numpy`, `pandas` y `matplotlib`).
2. Ejecutar **Reiniciar y ejecutar todo** (*Restart and run all*).
3. El código utiliza semilla fija (`SEED = 42` para datos y `seed = 0` para pesos) para reproducir exactamente las tablas y figuras del reporte.

## Resultados principales ($N = 20$)
- **Extrapolación $(20, 40]$ días:** la PINN global reduce el error relativo normalizado de `0.4947` / `0.5375` (NN) a `0.0043` / `0.0127` en $(C, O)$.
- **Papel de la colocación:** restringir los puntos de colocación a $[0, T/2]$ produce una interpolación casi exacta (`0.0001` / `0.0003`), pero falla en extrapolación (`0.3458` / `0.5907`).
- **Costo computacional:** la PINN requiere $\approx 4.9\times$ más tiempo de entrenamiento en CPU (`88.0 s` frente a `17.8 s`).

## Enlaces
- **Video explicativo (YouTube):** [Agregar enlace]
