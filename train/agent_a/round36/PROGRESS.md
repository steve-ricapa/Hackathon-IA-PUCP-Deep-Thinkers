# R36 · recuperación direccional regional

**Cerrado sin promoción.** El oráculo exacto de dirección gruesa R35 se reproduce en **0,614822169** (E0/E1), pero en el histórico C0–C2 da **0,556367764**. El mejor modelo temprano fue **0,553450023** en 79 horas E1, **+0,000273826** frente a R28; la mayor parte de la ganancia se conserva aunque se retire la rotación y quede sólo la reducción de rapidez. No hubo evaluación de candidatos en C0–C2; R17 sigue como campeón histórico.

## Cuántos grados de libertad hacen falta

Diagnóstico congelado antes de leer C0–C2, SHA-256 local del manifiesto `399d4d4b0cbb019b84da5d23ee2675154eac8281e4b1c0db57d61f6dbe6be152`. E0/E1 **112/79** h, C0/C1/C2 **111/104/112** h, una muestra cada 3 h UTC × 2.450 píxeles; D/P de R16, RH/T y detalle fino de R28 fijos. La intervención a 9 km es `B + P(Rθ(DB)−DB)` y conserva `||DB||`. En WRF grueso <0,3 m/s no hay cambio de dirección. Los oráculos restringidos minimizan SSE U/V normalizada al reconstruir sobre WRF, **no** SSE de celdas D; se ajustan por hora usando las etiquetas de esa hora y no se exportan como coeficientes de predicción. Se verificó el gradiente por diferencias finitas y la equivalencia con la SSE de WRF; L-BFGS multicomienzo no certifica mínimo global. El gradiente máx. de las soluciones fue <4,3×10⁻⁵ en la normalización usada.

| Oráculo a 9 km | E0/E1, 191 h | C0–C2, 327 h | % de la ganancia de dirección exacta en C0–C2 |
|---|---:|---:|---:|
| R28 | 0,549517 | 0,494756 | — |
| Global, 1 ángulo por hora | 0,550547 | 0,495962 | 1,96 % |
| Regional, 4 áreas | 0,552815 | 0,498006 | 5,28 % |
| Regional, 8 áreas | 0,556419 | 0,500530 | 9,37 % |
| Regional, 16 áreas | 0,561042 | 0,504126 | 15,21 % |
| Regional, 32 áreas | 0,568780 | 0,511584 | 27,31 % |
| Coseno, 4 modos | 0,552775 | 0,498490 | 6,06 % |
| Coseno, 8 modos | 0,556146 | 0,501227 | 10,50 % |
| Coseno, 16 modos | 0,562519 | 0,506511 | 19,08 % |
| Coseno, 32 modos | **0,571548** | **0,514797** | **32,53 %** |
| Rapidez exacta por celda D, dirección B | 0,568550 | 0,524893 | — |
| Dirección exacta por celda D, rapidez B | **0,614822** | **0,556368** | 100 % |

Dirección exacta C0/C1/C2: **0,550979/0,557951/0,560911**. Agrupado recupera **46,33 %** de la SSE gruesa y deja RMSE U/V **1,244876/1,145186 m/s**; quedan **0,043632** al objetivo. Ninguna representación probada de 1–32 llega a 0,60 siquiera en E0/E1, ni a 0,52 agrupado histórico. En E0/E1 la única que pasa 0,60 **entre las probadas** es celda exacta: no se midió la dimensión mínima entre 33 y toda la rejilla. En el histórico ni la dirección WRF conocida satisface el objetivo con este contrato. Esto no es una cota universal para todo método de rapidez fija (el ángulo WRF puede no minimizar SSE con escalas U/V distintas, detalle fijo y P no diagonal). La rapidez exacta sola aporta **+0,030137** en el histórico; no sumar ambas ganancias sin un contraste conjunto. El oráculo previo que conoce el vector completo grueso de R28 había medido **+0,160362** en ese soporte; ahí también cambia la rapidez.

## Dirección aprendida: contraste de marcos y de magnitud

Ajuste relativo con predicciones OOF de R28: **48 h → 48 h** dentro de E0, con purga de 24 h; final **104 h purgadas E0 → 79 h E1**. Se entrenan regresiones modales de los coeficientes angulares y de momentos complejos en tres marcos: absoluto, relativo a GFS y relativo a R28; todas las comparaciones de un mismo rango comparten predictores GFS causales. La media compleja conjunta `E[S exp(iθ)|X]` usa magnitud y dirección juntas; la alternativa factorizada multiplica dos expectativas y el brazo de cuerda usa `||DB||` por el primer momento direccional (sin normalizar su norma a 1). En E1 la norma de la cuerda es informativa de forma descriptiva: para los intervalos 0,25–0,5 / 0,5–0,75 / 0,75–1 el coseno medio respecto a WRF fue **0,458/0,651/0,864**, respectivamente. Eso no calibra una probabilidad ni garantiza mejora del SCORE.

| Contraste en E1 | SCORE | Δ frente a R28 |
|---|---:|---:|
| R28 | 0,553176197 | 0 |
| Rotación aprendida de 4 modos | 0,552733340 | −0,000442857 |
| Rotación 16, sólo reloj / GFS actual / historial | 0,550492 / 0,550209 / 0,549958 | todas negativas |
| Momento conjunto 16 absoluto / relativo GFS / relativo R28, reemplazo | 0,433444 / 0,421482 / 0,496326 | todos negativos |
| Los mismos momentos, mezclados con pesos OOF | 0,553310 / 0,553251 / 0,553203 | pequeñas, no direccionales por sí solas |
| Cuerda relativa a R28, con contracción y rotación, peso OOF 4,63 % | **0,553450023** | **+0,000273826** |
| Misma cuerda, sólo contracción radial, mismo peso | 0,553421376 | +0,000245179 |
| Misma cuerda, sólo dirección (normalización a unidad), mismo peso | 0,553220098 | +0,000043901 |

La ventaja pareada de añadir dirección a la contracción es sólo **+0,000028647**. La mezcla completa recupera **0,2504 %** de SSE gruesa, **0,4234 %** del Δ SCORE del oráculo exacto E1 y **0,585 %** del margen E1 a 0,60. RMSE RH/T/U/V **7,188141 / 0,768981 / 1,427850 / 1,246604**; RMSE de rapidez empeora **1,261→1,267 m/s**. Gana ambas semanas E1 (peor exclusión **+0,000210**) y pierde uno de cuatro episodios de 72 h (**−0,000196**). El brazo de rotación pura pierde en ambos pliegues, y el ajuste OOF le asigna peso cero (16 modos). La mejora temprana es recuperación marginal por contracción, no evidencia de dirección aprendida a escala suficiente; tampoco muestra qué información sería recuperable con otras entradas. E1 exploratorio y dependiente, no validación prospectiva.

## Intervención dentro de A1 y R10

- **A1 e21**: fuente nativa, checkpoint/normalizador/forecast verificados por SHA. Replay CPU sobre E0: error máximo **1,22×10⁻⁴** en cuatro variables bajo tolerancia declarada; normalizadores reajustados idénticos. Es el miembro temprano R10 de la receta A1, no un sustituto silencioso del A1 original no recuperado. [Protocolo](A1_PROTOCOL.md): mismo tronco y 130 coeficientes de viento de la última convolución, SSE gruesa con/sin penalización angular transversal. E0 interno base/UV/dirección **0,522941/0,519438/0,516049**; E1 **0,533443/0,535751/0,535561**. El refit U/V gana a su ancla sólo en E1, pero la penalización direccional **pierde contra su control en ambos**. No cambiar el ensamble histórico ni afirmar un refit del A1 completo.
- **R10 `low8`**: se reprodujo el delta histórico bit a bit en E0/E1 antes de modificar el kernel. Se inyectó similitud de cuerda relativa continua GFS→WRF estimada OOF semanal purgada, con controles de reloj, rapidez y vector cartesiano. Δ vs R28 con ese **único término** sustituido: cuerda **−0,000002574 / −0,000012823**, cartesiano **+0,000000540 / −0,000006251**, reloj **+0,000002571 / +0,000002981** (E0/E1). La dirección continua no mejora su control y no se escaló a reajustar toda la cadena.

## Verificación y decisión

**5 pruebas** dirigidas en el histórico y el clon preparado; replay en 79 h sin miembro `Y`, tanto de la rama relativa como de la cuerda mejor, con **error 0** en campos y mezclas recargados. Requiere D/P y bancos privados R28; no certifica el DAG autónomo de R28, con fuentes R3/R8 históricas ausentes en el clon. Preservados `RESULTS.csv`, diagnósticos por corte y hashes en `.private/experiments/round36/`. C0–C2 distintos de E y ampliamente reutilizados, sólo abiertos en el diagnóstico congelado. Sin C3/test/leaderboard/submissions.

La siguiente hipótesis justificable no es «más sectores» ni más ajuste de los mismos coeficientes: necesita una señal causal que explique **variación espacial de dirección y rapidez conjunta dentro de la banda de 9 km**. [Diseño y antecedentes](EXPERIMENTS.md) · [reproducción](REPLAY.md) · [conformidad](CONFORMITY.md). Referencia metodológica: Kassis, Agarwal, He, Patel y Brueckner (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065); sin datos externos de bibliografía.
