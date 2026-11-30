# R33 · WindNinja / biblioteca direccional — cerrado sin promoción

**Resultado:** el solver de masa funciona con GFS y DEM oficiales. La biblioteca aproxima su salida, pero no hay evidencia de un aporte predictivo incremental relevante sobre R28, en particular a 9 km. No se alcanzó 0,60 ni se abrió C0–C2. R28 permanece como control de replay, no como cadena certificada.

## 1–3 · Motor, geometría y coste

**WN0.** En plano a 5 m/s, las cuatro direcciones siguieron la convención meteorológica y su rotación UTM, con error <0,03 m/s. La montaña idealizada alteró el flujo; a 2/5/10 m/s el máximo RMS entre respuestas normalizadas fue 0,00159. La entrada espacialmente variable en plano dio 0,03697 m/s RMS respecto al forzamiento y el control de rotación geográfica 0,00397 m/s RMS; la recarga fue idéntica. La interpolación bilineal coincide con `train/shared.geo` en float64. EPSG:32718, DEM 71×37 a 3 km, viento interpolado por componentes, convergencia WRF hasta 0,541°. Los 177 centros exteriores replican numéricamente el borde del DEM; el halo de viento se toma de GFS. Altura 10 m AGL, U/V E/N geográfico, pasto uniforme y masa neutral son **supuestos**, no observaciones. Véase [conformidad](CONFORMITY.md).

**WN1.** La muestra de 24 h se eligió sólo con GFS. SCORE de GFS bilineal **0,34224549**, masa sobre DEM plano **0,34284056**, masa sobre DEM real **0,34595278** y R28 **0,49956250**. Real menos plano: RMS U/V **0,22217/0,16192 m/s**. El relieve cambia la solución más allá del remuestreo; eso no implica que explique el residual de R28.

| E0/E1, 191 horas | SCORE (RH/T fijos) | RMSE U/V (m/s) |
|---|---:|---:|
| GFS bilineal | 0,373658745 | 2,19816 / 2,13641 |
| Ancla GFS reproyectada sin solver | 0,373694169 | — |
| WN1 masa directa | 0,376612847 | 2,19494 / 2,11425 |
| GFS + climatología horaria de prefijo | 0,515720598 | 1,63980 / 1,38546 |
| Etapa R14 del banco cronológico | 0,549497715 | 1,43337 / 1,26435 |
| R28 cached forward | **0,549516598** | **1,43329 / 1,26425** |

WN1 redujo la SSE normalizada U/V respecto a GFS (805.460→794.424), pero empeoró el RMSE de rapidez (**2,23123→2,26279 m/s**). El MAE direccional circular pasó de **57,86° a 57,68°** en celdas donde tanto predicción como referencia superan 0,1 m/s; el número de celdas válidas se registra por predictor. No confundir esta medida condicional con la comparación de SCORE/U/V sobre todos los píxeles.

**WN4.** El release Windows 4.0.0 incluye masa y NinjaFOAM (`simpleFoam`). CFD rechaza malla interna de 3 km en este dominio; la de **1,5 km** completó 0°/90°/180°/270° a 5 m/s, con el mismo DEM oficial y salida pedida a 3 km. Diferencia relativa L2 respecto a masa: **26,55 / 25,42 / 23,24 / 19,74 %**. El proceso dio salidas finitas y terminó sin reintento por fallo de `simpleFoam` en los cuatro casos; esto no establece convergencia de malla ni certifica recirculación/sotavento. El [código oficial de inicialización CFD](https://github.com/firelab/windninja/blob/4.0.0/src/ninja/griddedInitialization.cpp#L79-L118) usa rapidez media y dirección de U/V medios para el forzamiento de frontera. No se ejecutó un contraste binario con dos campos de igual promedio ni se puntuó CFD contra WRF. No se amplió a 12 direcciones.

| Etapa | Corridas únicas | Tiempo de reloj del subproceso |
|---|---:|---|
| WN1 directa | 191 | mediana/p95/máx **0,891/2,110/4,742 s**; suma **201,34 s** |
| WN2 biblioteca | 12 | mediana **0,669 s**; suma **8,35 s** |
| WN3 operador reducido | 25 | suma **43,11 s** |
| WN4 CFD | 4 | **122,32 / 79,85 / 76,84 / 84,90 s**; suma **363,91 s** |

Son tiempos de reloj, no segundos de CPU acumulados ni latencia del producto. No se midió RAM pico. El timeout exterior original de `full` dejó 185 resultados reutilizables; el de CFD dejó dos. Se reanudó hasta completar ambos paneles; la tabla no incluye intentos abortados ni tiempos de Python.

## 4 · ¿La biblioteca aproxima al solver directo?

**WN2.** Sí, la variante de 12 direcciones, normalización por entrada y mezcla vectorial (`lib-input-vector`) dio **0,37659909** directo y discrepancia RMS de **0,14547/0,10998 m/s** en U/V respecto a WN1. Vecino más próximo: **0,22626/0,26284 m/s**; piso de la ecuación (6) con normalización por entrada: **0,38572/0,45364 m/s**. `lib-27000-floor` sólo obtuvo **0,36402775** directo. Son aproximaciones a masa neutral; no se replicaron mosaicos ni la sombra de 300 m del artículo. La variante que más se parece al motor no es la mejor corrección exploratoria de R28.

**WN3.** Homogeneidad a 0,5×/2×/0,1×: error relativo **1,08/0,95/3,87 %**; aditividad **1,23 %**. El operador local afín de 12 modos geométricos, diferencias centrales y ancla interpolada dio **0,37603244** y discrepancia U/V **0,17253/0,13026 m/s** vs WN1. Aprobar <5 % en los patrones probados no demuestra linealidad global. No se amplió a bases localizadas ni a operadores por estado: WN3 no superó a la biblioteca vectorial en la aproximación.

**WN5/borde.** En un caso GFS, α=0,5/2 alteró la respuesta neutral **18,24/9,62 %**; esto no mide estabilidad atmosférica ni demuestra valor predictivo. El halo adicional de DEM de 6 km cambió **0,05210 m/s** RMS en todo el dominio y **0,00779 m/s** en el interior (tres celdas excluidas por lado). No se ajustó selector de estabilidad ni se inventaron variables atmosféricas.

## 5–8 · Complementariedad, 9 km, transferencia y resultado híbrido

**WN6.** `D = P−G` (física menos bilineal) correlacionó sólo **0,0314/0,0265** con `WRF−R28` en U/V en E0/E1. El oráculo diagonal sobre D recupera **0,0845 %** de SSE normalizada total, o **0,1286 %** de la banda gruesa en su propio ajuste a 9 km. Son diagnósticos sobre etiquetas, no predicciones. `P−B` mezcla la posible señal física con una dirección hacia otro predictor; no acredita aporte incremental. El contraste conjunto mantiene el mismo esquema ridge y controles de relieve, R22 potencial y ancla reproyectada, y añade únicamente `P−G` directo.

**WN7.** E0 aporta 112 horas puntuadas; quedan **104 h OOF** después de purgar 24 h antes de E1. E1 tiene **79 h**, cada 3 h UTC. No hay un OOF anterior equivalente para calibrar y evaluar E0. Se acumula SSE por píxel/hora antes de RMSE/SCORE; las métricas a 9/15/27 km usan el D/P histórico ortogonal ponderado por área. Los porcentajes positivos recuperan SSE gruesa vs R28 en el mismo soporte.

| Contraste en E1 | SCORE | SSE normalizada U/V | SSE gruesa 9 km recuperada |
|---|---:|---:|---:|
| R28, α=0 | 0,553176197 | 124.292,21 | 0 % |
| Directo `P−B`, escalar global | 0,553223182 | 124.250,71 | +0,041 % |
| Directo `D`, diagonal gruesa 9 km | 0,553059686 | 124.408,63 | −0,122 % |
| Junta 9 km **sin** WindNinja directo | 0,553270974 | 124.209,50 | +0,088 % |
| Junta 9 km **con** WindNinja directo | 0,553087340 | 124.381,65 | −0,094 % |
| R22 potencial, diagonal gruesa 9 km | 0,553119860 | 124.339,58 | −0,050 % |
| Relieve local, diagonal gruesa 9 km | 0,553316359 | **124.172,45** | +0,127 % |
| Biblioteca piso `D`, diagonal gruesa 9 km | 0,553282955 | 124.210,73 | +0,086 % |
| Biblioteca piso `D`, matriz global (mejor SCORE exploratorio) | **0,553325142** | 124.173,70 | +0,143 % |

La mejor matriz redujo el RMSE U de **1,429641 a 1,427555 m/s** (−0,146 %) pero aumentó V de **1,247494 a 1,247876 m/s** (+0,031 %). RH/T permanecieron **7,188141/0,768981**. Recuperó **0,143/0,208/0,315 %** de SSE gruesa a 9/15/27 km; rapidez empeoró **1,26095→1,26854 m/s**. Aventaja al control sencillo de relieve en sólo **0,00000878** de SCORE y tiene mayor SSE U/V normalizada total. Añadir el solver directo a la junta empeoró SCORE **−0,00018363** y SSE gruesa a 9 km. En H5 la corrección fina directa `P−B` aporta sólo **+0,00001248** de SCORE y no toca la banda gruesa de 9 km.

El mejor híbrido supera R28 en **+0,00014895** en E1 y en sus dos semanas (**+0,00038016/+0,00005154**); gana 4 de 5 bloques de 72 h con observaciones y el peor cae **−0,00042777**. Quitar una semana deja como peor diferencia **+0,00005154**. Son bloques dependientes de **un único** tramo usado para comparar variantes; no se infiere significancia tratando píxeles u horas como réplicas independientes. Desgloses de semanas, exclusiones, 24/72 h, regiones de elevación, borde/interior y terciles de rapidez GFS quedan en `evaluation.json` y el resumen en `RESULTS.csv`, ambos privados. No se ampliaron H3/H6–H9, ni se congeló un candidato para C0–C2.

## 9 · Distancia a 0,60

Quedan **0,04667486** puntos para 0,60 en E1: la matriz recuperó sólo **0,318 %** del margen inicial de E1. No es un score de 191 h ni una evaluación prospectiva. En el control histórico C0–C2 (distinto soporte, **0,494755839**), el margen es **0,105244161**. Con RH/T históricos fijos, alcanzar 0,60 requeriría aproximadamente **33 %** menos RMSE conjunto U/V si ambos reducen en la misma proporción (≈56 % menos SSE). R33 no demuestra un mecanismo de esa magnitud.

## 10 · Reproducción y próximo paso

Ver [instalación y comandos](INSTALL.md). En un clon limpio con un entorno Python nuevo ejecutamos `smoke`, `pilot` y `library`, sin cachés históricas y con un NPZ local que contenía el prefijo de GFS/timestamps y **ningún** miembro `Y`. Las 24 salidas del piloto y los 12 campos de la biblioteca coincidieron bit a bit con los archivados. El segundo `pilot` reutilizó las 24 simulaciones. En el entorno histórico pasaron 9 pruebas y se repitió `evaluate`; en el clon pasaron 8 y se omitió sólo D/P de R16, que no está versionado allí. No se repitieron todas las simulaciones en el clon.

`evaluate` necesita R28 archivado, D/P de R16 y las fuentes históricas de los controles para reproducir **todos** los números. El banco `R28_CACHED_FORWARD` no certifica ajuste autónomo, exportación/recarga RH/T/U/V sin WRF ni compatibilidad operativa. Tras resolver dependencias básicas, la comprobación de imports en el clon falla antes de leer datos: el camino por `round27/baseline.py` no encuentra `train.agent_a.round8`, y la entrada directa `round28.baseline` no encuentra `train.agent_a.round3` vía `round6.competitive`. También faltan fuentes y linaje de la cadena. Véase [R28 STATUS](../round28/STATUS.md).

Para repetir el contraste existente (sin abrir otros cortes), desde el entorno histórico ya documentado: `python -B -u -m train.agent_a.round33.run evaluate`. Para reproducir sólo el motor sin etiquetas desde un clon, empezar por `python -B -u -m train.agent_a.round33.run smoke`, luego `pilot` y `library`. Para certificar R28 por separado: recuperar primero las fuentes y el roster verificables, reconstruir los prefijos R3 OOF→R4→R7 y reinstanciar A1/rama/R10/R12/R14/R17 antes de auditar exportación y latencia. No usar una copia de las cachés como sustituto del ajuste.
