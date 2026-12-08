# Reporte del producto · Deep Thinkers

**Integrantes:** Steve Ricapa, Jean Luka Terrazo Santiago, Juan David Velo Poma, Jean Piero Huaylla
**Producto:** Chakra 3K · se ejecuta en local, ver [README](README.md)
**Video pitch:** _[link]_

---

## 1. ¿Qué modelo o arquitectura usaron?

Una **mezcla de dos modelos** que se equivocan distinto, `0.6 · A + 0.4 · B`, con dos ajustes que salen de mirar
cómo se generó la data: una corrección de las **00 UTC** y **recencia**.

- **A · Proceso gaussiano local + 6 U-Net** (Jean Piero). Un proceso gaussiano por variable predice la anomalía
  respecto a la climatología horaria. Usa el GFS de las horas cercanas **sin cruzar de día** (en la data, el WRF se
  reinicia cada día a las 00 UTC: el salto entre las 23 y las 00 UTC es 2–3 veces mayor que entre otras horas) y la
  media del GFS desde las 00 UTC. Kernel lineal + RBF con ciclo diario, dominio dividido en 14 × 5 bloques, 3 juegos
  de hiperparámetros. Se combina con 6 U-Net (FiLM por hora, mixup, pérdida igual a la métrica) con pesos por
  variable y hora ajustados en 3 cortes de validación.
- **B · Ensamble de 28 U-Net residuales** (Jean Luka). Base física (GFS interpolado a 3 km + sesgo medio por píxel y
  hora) que una U-Net corrige con ventanas del GFS de distinto largo (de t−2..t+2 hasta ±24 h), el contexto del GFS
  completo 17×13, la hora del día y de 5 a 9 mapas de relieve derivados del DEM. Pérdida: MSE de cada variable dividido
  entre su RMSE de climatología (la misma ponderación de la métrica). EMA de pesos, CNN tipo starter para diversidad
  y 2 rondas de pseudo-etiquetado con el GFS del test.
- **Corrección de las 00 UTC.** El WRF se reinicia cada día a las 00 UTC y a esa hora es casi una interpolación del
  GFS: una regresión por píxel sobre las 4 × 4 celdas GFS más cercanas reemplaza el 80–90 % de la mezcla a esa hora
  (público 0.50996 → 0.51208).
- **Recencia.** El test es julio–agosto (estación seca) y el train va de febrero a junio: las últimas semanas se
  parecen más. El GP de A da más ruido a las horas viejas (`exp(edad / 60 días)`) y en B se suma la mitad de la
  diferencia entre 10 U-Net entrenadas con y sin más peso a lo reciente (`exp(−edad / 45 días)`).
- **A sin U-Net (v17).** Las 6 U-Net de A se ajustaron para A sola; dentro de la mezcla con B, que ya son U-Net,
  restaban. En la versión final A es solo el proceso gaussiano.
- **GP con menos ruido y 2 semillas (v19).** El ruido del GP con recencia se reduce a la mitad (queda menos suavizado
  y complementa mejor a B) y la diferencia de las U-Net con y sin recencia se promedia en 2 juegos de semillas.
  Público: 0.51208 → 0.51622 (recencia) → 0.51666 (v17) → **0.51832** (v19). En 3 cortes de validación, v19 mejora
  +0.0017 / +0.0007 / +0.0030 frente a v17.

Todo se entrenó **solo con la data oficial**. Validación con cortes temporales (nunca aleatorios): 16–30 de junio
para B y 3 cortes entre el 27 de abril y el 30 de junio para A.

| | |
|---|---|
| Arquitectura | Proceso gaussiano local con recencia (A) y ensamble de 28 U-Net residuales + 40 U-Net de recencia (B), mezcla 60/40, corrección 00 UTC por regresión por píxel |
| Parámetros / tamaño de los pesos | A: el GP no tiene pesos entrenables, se ajusta con `train.npz`. B: ~190 M parámetros (394 MB en float16) + 4 × 77 M de las U-Net de recencia (4 × 166 MB) |
| Score en el leaderboard público | **0.51832** (v17: 0.51666 · v16, con U-Net en A: 0.51622 · sin recencia: 0.51208 · sin corrección 00 UTC: 0.50996 · A sola: 0.50296 · B sola: 0.49727) |
| Score en tu validación local | Mezcla final (proxy con 10 U-Net en vez de B): 0.5312 / 0.5202 / 0.5055 en 16–31 may / 1–15 jun / 16–30 jun. A: 0.4912 (3 cortes abr–jun) · B: 0.4782 (16–30 jun) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | CPU, sin GPU: ~1 min la parte A (GP) y 2–5 min las 28 U-Net de B para 150 horas (4 días con las ventanas), medido con 1 núcleo; las 40 U-Net de recencia suman un tiempo parecido al de B. La primera vez se suman ~10 min para ajustar el GP (se guarda en caché) |

## 2. ¿Para quién es y qué problema le resuelve?

Para el **agricultor del Callejón de Huaylas** (Huaraz, Carhuaz, Yungay, Caraz, Recuay) que cultiva papa, maíz,
habas o quinua entre 2500 y 4000 m. Cada día decide tres cosas con información pobre:

- **¿Esta noche hiela?** Si no cubre o riega a tiempo, pierde la siembra. Hoy se guía por la experiencia o por
  el pronóstico de Huaraz, que no es el de su chacra: 500 m más arriba la mínima puede ser 3 °C más baja.
- **¿Cuándo fumigo?** Si hay mucho viento el producto se va a la chacra vecina; si hay calma o aire muy seco, se
  pierde por deriva o evaporación. Fumigar en mala hora es pagar el producto dos veces.
- **¿Cuándo riego?** Con agua escasa en época seca, regar a la hora de mayor evaporación es desperdiciarla.

Con Chakra 3K abre la app, elige su chacra y ve, para los próximos 3 días, qué noches hiela y a qué hora, en qué
horas puede fumigar y a qué hora conviene regar. Con un botón se lo manda por WhatsApp a su familia o a su
cooperativa. Elige su chacra en un mapa con un clic y su cultivo, porque la papa no aguanta la helada igual que
la quinua.

**Segundo usuario: la agencia agraria, la municipalidad o la cooperativa.** Con una sola corrida del modelo, la
vista de la comunidad ordena los 13 pueblos del Callejón por la noche más fría y dice dónde se puede fumigar, para
mandar un solo aviso a todos.

## 3. ¿Cuál es la propuesta de valor del producto?

**El pronóstico de su chacra, no el de la provincia, convertido en tres decisiones del día.** Lo medimos con la
data oficial: en febrero–junio de 2024, en las zonas de cultivo del Callejón (2500–4000 m), **3 de cada 4 alertas de
helada del pronóstico global de 27 km habrían sido falsas** (3511 de 4607) y **no habría visto el 29 % de las heladas
reales** (45 de 155), comparado con el WRF a 3 km que Chakra 3K reproduce con 0.9 °C de error. Cada falsa alarma es
una noche cubriendo o regando para nada; y tras varias, el agricultor deja de creer en las alertas. Evita perder una
siembra por una helada que el pronóstico de 27 km no vio, y evita repetir fumigaciones (producto y jornales) por
hacerlas con viento o aire seco.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Resolución:** las apps de clima comunes usan modelos globales de 9–27 km o la estación de la ciudad. En el
  Callejón eso mezcla valle, laderas y nevados. Chakra 3K usa un modelo de IA entrenado contra el WRF a 3 km: en
  la app se ve, lado a lado, el mapa del GFS y el de 3 km.
- **Decisiones, no datos:** no muestra "12 °C, 70 %, 8 km/h"; dice *"fumiga el martes de 7 a 10"* y *"la noche
  del jueves hiela a las 5:00, cubre o riega en la tarde"*. Las reglas usan índices agronómicos estándar (Delta T
  para fumigación, déficit de presión de vapor para el riego).
- **En su idioma:** el plan y los avisos se pueden mandar en quechua de Áncash.
- **Ligero:** correr el WRF a 3 km toma minutos de cómputo por día simulado y mucha memoria (Carhuancho et al., 2025);
  Chakra 3K da los mismos mapas en una laptop, en un par de minutos para 4 días de pronóstico.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Entrada:** `gfs_forecast.py` baja el pronóstico GFS de Open-Meteo (grilla 17 × 13, 0.25°, RH, T, U, V cada
   hora): 48 h pasadas (para las ventanas del modelo) y 4 días hacia adelante. Se guarda en caché una hora para
   respetar el límite gratuito de la API.
2. **Modelo:** `modelo_final.py` corre **el mismo modelo de la submission final (v19)**: el proceso gaussiano con
   recencia de la parte A (ajustado con `data/train.npz` y guardado en caché), las 28 U-Net de la parte B
   (`models/ensemble.pt`) más la corrección de recencia (`models/recencia_unet_*.pt`), la mezcla 60/40 y la
   corrección de las 00 UTC. Salida: mapas de 70 × 35 píxeles de
   3 km por hora.
3. **Producto:** `agro.py` toma la serie horaria del píxel de la chacra y calcula temperatura, humedad, viento,
   punto de rocío, Delta T y déficit de presión de vapor. Con eso arma las alertas de helada según el cultivo, las ventanas de fumigación (viento 3–15 km/h, Delta T 2–8 °C, de día) y la recomendación de riego.
   `app.py` lo muestra en Streamlit: tarjetas de alerta, resumen por día, gráfico hora por hora (3 km frente a
   27 km), el mapa de la próxima noche y un panel de confiabilidad con el error del modelo frente al GFS.
4. **Caso real:** una vista compara, noche por noche de febrero a junio de 2024, las alertas que daría el GFS con lo
   que pasó en el WRF a 3 km (falsas alarmas y heladas no vistas), con el mapa de la peor noche (3 de junio).
5. **Alrededor del modelo:** la **lluvia** del punto de la chacra (Open-Meteo), la única variable que no sale del
   modelo porque la competencia no la incluye: no se recomienda fumigar si llueve en las 3 horas siguientes ni regar
   si el día suma 5 mm o más. Y un botón que arma el plan como **mensaje de WhatsApp** (o SMS), porque así se informa
   el agricultor.

**Confiabilidad (validación fuera de muestra, 16–30 de junio de 2024, una sola red del modelo):** el error de
temperatura frente al WRF baja de 3.7 °C (GFS interpolado) a 0.9 °C (−76 %); humedad de 15.1 % a 9.8 % (−35 %);
viento U de 2.5 a 1.6 m/s (−34 %) y V de 2.6 a 1.5 m/s (−41 %). El modelo final es mejor que esa red.

## 6. Limitaciones y próximos pasos

- **El modelo predice la temperatura del aire a 2 m**, no la del suelo ni la de la hoja. En noches despejadas la
  helada en la planta empieza antes: por eso avisamos desde 2 °C.
- **El modelo no predice lluvia ni nubosidad.** La lluvia se toma del pronóstico de Open-Meteo a 27 km (no se baja a
  3 km) y la nubosidad no se usa, aunque una noche despejada hiela más.
- **Entrenado con febrero–junio de 2024** (sobre todo época de lluvias): en meses muy distintos puede perder
  precisión. Con más años de WRF mejoraría.
- **Salto a las 19:00 (00 UTC):** en la data, el WRF se reinicia cada día a las 00 UTC y esa hora es un salto
  aislado (su error frente al promedio de las horas vecinas es 4 veces el de otras horas). El modelo lo aprendió
  porque la métrica lo evalúa; en el producto esa hora se reemplaza por el promedio de las 18:00 y las 20:00 para
  que no dispare alertas falsas.
- **El viento es la variable más difícil** (U y V tienen el peor score de las cuatro); las ventanas de fumigación
  son orientativas.
- **Corre en local** porque el proceso gaussiano necesita `train.npz` y la data de la competencia no se puede
  redistribuir. Con permiso de los organizadores, el siguiente paso sería un servidor que actualice el pronóstico
  4 veces al día y **mande solo** las alertas por WhatsApp o SMS (hoy el agricultor aprieta el botón), también en
  quechua. La traducción al quechua es preliminar (frases fijas con vocabulario básico): debe revisarla un hablante
  nativo antes de usarla con agricultores.
- **Umbrales por cultivo:** papa y maíz se dañan desde −2 a −3 °C en la planta (FAO, 2010, *Protección contra
  las heladas*, cuadro 4.5); la quinua tolera −4 °C en hojas jóvenes, pero en floración −4 °C le quita 66 % del
  rendimiento (Jacobsen et al., 2000). Son valores de referencia: hay variedades nativas más tolerantes. Falta
  validarlos con agricultores y con la agencia agraria de Huaraz, y sumar más cultivos (haba, cebada, oca).
