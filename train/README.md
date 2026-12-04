# train/ · Modelo final de Deep Thinkers

`submission_notebook.ipynb` es el notebook reproducible de la entrega: **mezcla de dos modelos, 0.50996 en el
leaderboard público** (la corrida del notebook dio 0.50991; la diferencia viene de las U-Net en GPU).
Corrido de principio a fin **solo con la data oficial**, genera `submission.csv` y los pesos de `models/`.

## Cómo correrlo

- **Kaggle (recomendado):** *Code → New Notebook → File → Import Notebook* con este archivo, con la data de la
  competencia como *Input* y *Accelerator → GPU T4 x2*. *Save Version → Save & Run All* (~2 h 10 min).
  En la pestaña *Output* quedan `submission.csv` (la final), `submission_jp.csv`, `submission_v12.csv` y `models/`.
- **Colab:** sube el notebook, activa la GPU T4, crea `data/` con los 4 archivos de Kaggle y *Ejecutar todas*.

## Modelo

| Parte | Modelo | Autor | Público solo |
|---|---|---|---|
| A | Proceso gaussiano local + 6 U-Net | Jean Piero Huaylla | 0.50296 |
| B | Ensamble de 28 U-Net residuales (v12) | Jean Luka Terrazo | 0.49727 |
| **C** | **Mezcla 60 % A + 40 % B** | equipo | **0.50996** |

**A · Proceso gaussiano local + 6 U-Net.** Un GP por variable predice la anomalía respecto a la climatología horaria
a partir del GFS de las horas cercanas **sin cruzar de día** (en la data, el WRF se reinicia cada día a las 00 UTC)
y la media del GFS desde las 00 UTC. Kernel lineal + RBF por el ciclo diario, dominio en 14 × 5 bloques, 3 juegos de
hiperparámetros. Se mezcla con 6 U-Net (FiLM por hora, mixup, pérdida igual a la métrica, Huber) con pesos por
variable y hora ajustados en 3 cortes de validación (el GP aporta 71–100 %).

**B · Ensamble de 28 U-Net (v12).** Base física (GFS interpolado a 3 km + sesgo por píxel y hora) que corrige una
U-Net residual con ventanas del GFS de distinto largo (t−2..t+2, contexto de 24 h, ±12 h y ±24 h), contexto del GFS
completo 17×13, hora del día y mapas de relieve; más CNN tipo starter y 2 rondas de pseudo-etiquetado con el test.

**C · Mezcla.** Los dos modelos se equivocan distinto (correlación de sus predicciones 0.977–0.997), así que el
promedio supera a ambos. Peso elegido en el público: 50/50 → 0.50976 · **60/40 → 0.50996** · 70/30 → 0.50937.
Pesos por variable (70/50 y 50/70) dieron 0.50976 y 0.50937: se quedó el 60/40 global.

## Historial (leaderboard público)

| Versión | Qué cambió | Público |
|---|---|---|
| v1 | 3 U-Net (ancho 48, t−2..t) + 3 CNN | 0.48125 |
| v2 | U-Net ancho 64, ventana t−2..t+2 | 0.48486 |
| v3 | Mezcla de configuraciones (ancho 128, 20 épocas, más peso a mayo–junio) | 0.49114 |
| v6 | + U-Net con contexto de 24 h | 0.49396 |
| v9 | + U-Net con terreno extendido / bloques SE | 0.49496 |
| v10 | + pseudo-etiquetado (3 alumnas) | 0.49550 |
| v11 | + 2ª ronda de pseudo-etiquetado | 0.49593 |
| v12 | + U-Net con horas futuras (±12 h, ±24 h) y recencia | 0.49727 |
| v13 | v12 + 9 redes más y 3ª ronda (descartada) | 0.49676 |
| Jean Piero | GP local + 6 U-Net | 0.50296 |
| **final** | **60 % Jean Piero + 40 % v12** | **0.50996** |

Probado y descartado (medido en validación): suavizado temporal, especialista de viento, pérdida RMSE, contexto de
48 h, promedios GFS de 3–7 días, corrección por régimen seco/húmedo, más épocas o redes más anchas, ventanas del
mismo día en las U-Net (`experimentos_v10.ipynb`). `experimentos_v9.ipynb` es el que llevó a la v12.
