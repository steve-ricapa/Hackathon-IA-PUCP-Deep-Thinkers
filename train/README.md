# train/ · Modelo final de Deep Thinkers

La submission final (**0.51832 en el leaderboard público**) sale de tres notebooks reproducibles, corridos en orden
y **solo con la data oficial** (cada uno toma como input la salida del anterior):

| Paso | Notebook | Qué hace | Público |
|---|---|---|---|
| 1 | `submission_notebook.ipynb` | Mezcla 60 % A + 40 % B (ver abajo) y pesos `models/ensemble.pt`, `models/unet_*.pt` | 0.50996 |
| 2 | `hora00_notebook.ipynb` | Corrige solo las 00 UTC con una regresión por píxel (<2 min, CPU) | 0.51208 |
| 3 | `recencia_v19.ipynb` | A = solo GP con recencia y ruido ×0.5; recencia en 2 × 20 U-Net de B; pesos `models/recencia_unet_{sin,tau45}{,_s1000}.pt` (~20 min de GPU si v17 ya generó los de semilla 0) | **0.51832** |
| (3) | `recencia_v17.ipynb` | Respaldo: GP con el ruido original y delta U-Net de 1 semilla | 0.51666 |
| (3) | `recencia_v16.ipynb` | Anterior: A con sus 6 U-Net, U-Net de B con τ = 60 | 0.51622 |

(La corrida del paso 1 dio 0.50991 frente a 0.50996; la diferencia viene de las U-Net en GPU.)

## Cómo correrlo

- **Kaggle (recomendado):** *Code → New Notebook → File → Import Notebook* con este archivo, con la data de la
  competencia como *Input* y *Accelerator → GPU T4 x2*. *Save Version → Save & Run All* (~2 h 10 min).
  En la pestaña *Output* quedan `submission.csv` (la final), `submission_jp.csv`, `submission_v12.csv` y `models/`.
- **Colab:** sube el notebook, activa la GPU T4, crea `data/` con los 4 archivos de Kaggle y *Ejecutar todas*.
- **Pasos 2 y 3:** agrega como *Input* la salida del paso anterior (`submission.csv` para el paso 2; para el paso 3,
  la salida del paso 2 renombrada `mezcla60_hora00.csv`, más `submission_jp.csv` del paso 1) y corre todo.

## Modelo

| Parte | Modelo | Autor | Público solo |
|---|---|---|---|
| A | Proceso gaussiano local + 6 U-Net | Jean Piero Huaylla | 0.50296 |
| B | Ensamble de 28 U-Net residuales (v12) | Jean Luka Terrazo | 0.49727 |
| C | Mezcla 60 % A + 40 % B | equipo | 0.50996 |
| **Final** | **C + corrección 00 UTC + recencia, A solo GP con ruido ×0.5 (v19)** | equipo | **0.51832** |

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

**Corrección de las 00 UTC.** En la data, el WRF se reinicia cada día a las 00 UTC: a esa hora su salida es casi una
interpolación del GFS de esa misma hora. Una ridge por píxel sobre la vecindad GFS 4 × 4, ajustada con las 123 horas
00 UTC del train, baja el error a esa hora de 0.20/0.18/0.13/0.14 a 0.16/0.09/0.05/0.06 (RMSE / denominador, RH/T/U/V)
y se mezcla 80–90 % con la predicción general. Las demás horas no cambian.

**Recencia (v16).** El test es julio–agosto (estación seca) y el train va de febrero a junio: las últimas semanas del
train se parecen más al test. (1) En el GP de A, el ruido de cada hora del train se multiplica por `exp(edad / 60 días)`,
así que el GP confía más en lo reciente. (2) En B, 10 U-Net se entrenan dos veces con las mismas semillas: sin
recencia (`P0`) y muestreando cada hora con peso `exp(−edad / 60 días)` (`P1`); se suma `0.5 · (P1 − P0)` a B.
Validación con 3 cortes (train anterior a cada corte), sobre la mezcla 0.6 · GP + 0.4 · U-Net + corrección 00 UTC:

| | 16–31 may | 1–15 jun | 16–30 jun | media |
|---|---|---|---|---|
| sin recencia | 0.52393 | 0.51922 | 0.49879 | |
| GP con recencia τ = 60 | +0.0034 | +0.0002 | +0.0021 | +0.0019 |
| GP τ = 60 + U-Net τ = 60 a medias | +0.0049 | +0.0004 | +0.0031 | **+0.0028** |

En el GP solo, τ = 45/60/90/150 dieron +0.0025/+0.0028/+0.0026/+0.0019 de media: una meseta, no un ajuste fino.

**v17: A solo GP y τ = 45 en las U-Net.** Reentrenando las 6 U-Net de Jean Piero en cada corte se vio que, dentro de la
mezcla con B, restan: sus pesos frente al GP se ajustaron para A sola, y B ya aporta U-Net. Quitarlas da
+0.0011 / +0.0017 / +0.0006. En las U-Net de B, τ = 30/45/60/90 dieron +0.0015/+0.0012/+0.0009/+0.0006 de media
(τ = 30 con un corte negativo): se eligió 45. v17 frente a v16: +0.0018 / +0.0017 / +0.0012. Sin efecto: recencia en
las U-Net de JP y en la ridge de 00 UTC, reajustar el peso A/B (0.5–0.75) o el peso del delta de U-Net.

**v19: GP con menos ruido y delta U-Net de 2 semillas.** Con recencia, el ruido `lam` de las recetas del GP sobra:
×0.5 empeora al GP solo en un corte, pero dentro de la mezcla con B mejora en los 3 (+0.0020 / +0.0008 / +0.0032) y en
un 4.º corte de control, 1–15 may (+0.0008); ×0.25/×0.5/×0.7 dan +0.0019/+0.0017/+0.0011 de media, todos positivos.
El delta de las U-Net con y sin recencia tiene correlación 0.53–0.68 entre semillas: promediarlo en 2 juegos baja su
varianza. v19 frente a v17: +0.0017 / +0.0007 / +0.0030. Descartados: corregir la deriva con el residuo medio del
corte anterior (por píxel empeora hasta −0.04), τ del GP distinto por variable y promediar GP de varios τ.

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
| mezcla | 60 % Jean Piero + 40 % v12 | 0.50996 |
| hora00 | + corrección de las 00 UTC | 0.51208 |
| v16-GP | + recencia en el GP (τ = 60 días) | 0.51498 |
| v16 | + recencia en las U-Net de B (a medias; corrida del notebook) | 0.51622 |
| v17 | A solo GP (sin sus 6 U-Net) y τ = 45 en las U-Net de B | 0.51666 |
| **final (v19)** | **ruido del GP ×0.5 y delta U-Net promediado en 2 semillas** | **0.51832** |

Probado y descartado (medido en validación): suavizado temporal, especialista de viento, pérdida RMSE, contexto de
48 h, promedios GFS de 3–7 días, corrección por régimen seco/húmedo, más épocas o redes más anchas, ventanas del
mismo día en las U-Net (`experimentos_v10.ipynb`). `experimentos_v9.ipynb` es el que llevó a la v12.
En la v16 (3 cortes): destilar la mezcla en U-Net alumnas con pseudo-etiquetas del test (−0.0012 a −0.0035 frente a no
hacerlo), bloques del GP desplazados, climatología con recencia, escalar las anomalías por hora y pesos GP/U-Net por
hora. Detalle en `BITACORA.md`.
