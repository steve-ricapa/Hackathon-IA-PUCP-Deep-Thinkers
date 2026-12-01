# train/ · Modelo de Deep Thinkers

`submission_notebook.ipynb` es el notebook reproducible de la entrega (v11, **0.49593** en el leaderboard público).
Corrido de principio a fin **solo con la data oficial** genera `submission.csv` y `models/ensemble.pt`
(los mismos pesos que carga `app/`).

## Cómo correrlo

- **Kaggle (recomendado):** *Code → New Notebook → File → Import Notebook* con este archivo, con la data de la
  competencia como *Input* y *Accelerator → GPU T4 x2*. *Save Version → Save & Run All* (~2 h).
  `submission.csv` y `models/ensemble.pt` quedan en la pestaña *Output*.
- **Colab:** sube el notebook, activa la GPU T4, crea `data/` con los 4 archivos de Kaggle y *Ejecutar todas*.

## Modelo (v11)

Ensamble de **21 redes**, promediadas (lista exacta en `MIEMBROS`, `ALUMNOS` y `ALUMNOS2`, celda 0):

- **Base física:** GFS interpolado bilinealmente a 3 km + sesgo medio por píxel y hora del día.
- **U-Net residual** (anchos 64 y 128) que corrige esa base con: horas t−2..t+2 del GFS (y en algunas redes
  t−24, −12, −6, −3 = contexto de 24 h), contexto del GFS completo 17×13, hora del día y mapas de relieve
  (elevación, pendiente, orientación, elevación relativa; en 4 redes además laplaciano, relieve a 51 km y lat/lon).
  Pérdida = MSE de cada variable dividido entre su RMSE de climatología (misma ponderación que la métrica). EMA de pesos.
- **CNN tipo starter** (anomalía sobre la climatología horaria), para diversidad.
- **Pseudo-etiquetado en 2 rondas:** 3 redes "alumnas" entrenadas con el train + las horas del test, usando como
  etiqueta la predicción del ensamble (peso 0.5). En la 2ª ronda el ensamble completo (con esas alumnas) vuelve a
  etiquetar el test y se entrenan 5 alumnas más. Solo usa inputs oficiales del test.

## Historial (leaderboard público)

| Versión | Qué cambió | Público |
|---|---|---|
| v1 | 3 U-Net (ancho 48, t−2..t) + 3 CNN | 0.48125 |
| v2 | U-Net ancho 64, ventana t−2..t+2, 5+5 redes | 0.48486 |
| v3 | Mezcla de configuraciones (ancho 128, 20 épocas, más peso a mayo–junio) | 0.49114 |
| v5 | EMA | 0.49081 |
| v6 | + U-Net con contexto de 24 h | 0.49396 |
| v9 | + 4 U-Net con terreno extendido / bloques SE (diversidad) | 0.49496 |
| v10 | + 3 alumnas con pseudo-etiquetado | 0.49550 |
| **v11** | **+ 2ª ronda de pseudo-etiquetado (5 alumnas más)** | **0.49593** |

Probado y descartado (medido en validación): suavizado temporal, especialista de viento, pérdida RMSE, contexto de
48 h, promedios GFS de 3–7 días, corrección por régimen seco/húmedo. Los notebooks `experimentos_v7.ipynb`
(validación por bloques de semanas) y `experimentos_v8.ipynb` (pseudo-etiquetado) documentan las dos últimas rondas.
