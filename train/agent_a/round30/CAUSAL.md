# R30-CAUSAL · protocolo previo

[Carhuancho et al. (2025)](https://doi.org/10.1016/j.aiig.2025.100143) motiva combinar meteorología espacio-temporal y relieve, y predecir RH/T/U/V. Usamos el diseño de [R30-AUDIT](PLAN.md), no replicamos la ConvLSTM ni sus datos. R2 (`round2/models.py`, `A-TIME`) expandió filtros y contrastó cambios de entrada; no aisló cobertura e historial a igual capacidad. R19 identificó memoria y huecos U/V; su pequeña ganancia con historia no identifica ciclos. R22 (`round22/neural.py`) ya probó directo/multi/agregado causal U/V (mezclas **0,483825/0,482901/0,483624** ConvLSTM; U-Net **0,485677**, con otra capacidad). Se conserva esa evidencia sin reentrenarla. Lo nuevo son las cuatro celdas pareadas, RH/T/U/V juntos y evaluación explícita por lead.

- Solo F=0: historia `[0,−1,−2]` vs `[0,−1,−2,−3,−6,−12,−24]`, rejilla reducida al soporte bilineal WRF vs 17×13. Ranuras constantes, máscara antes de toda operación espacial, lags UTC exactos; valores ausentes neutros. Estadísticas por nodo y climatologías por prefijo. U-Net residual compacta, DEM/coordenadas, reloj objetivo determinista. Sin GFS de horas posteriores a la emisión nominal t; disponibilidad real no certificada. WRF futuro solo **etiqueta** de ajuste cuando está dentro del prefijo.
- Dentro de cada celda, mismo modelo con salida condicionada al lead y pesos compartidos: control directo con pérdida solo h=0 y multihorizonte con pesos `[1,.5,.5]`. Mismas semillas (30), ejemplos (tripletas de etiquetas exactas), inicialización, 12 épocas AdamW `.002`, batch 32 y orden. No ajuste adicional para agregación: para un mismo objetivo s, pesos fijos R22 `.65/.23/.12` sobre leads 0/1/2 emitidos en s/s−1/s−2; renormalizar si falta la emisión. Nunca promediar campos de distintas horas válidas. Reportar también leads +1/+2 realineados a las mismas horas objetivo con sus tres emisiones existentes. H=0 directo es el control en cada cobertura; R28 es referencia externa solo a lead 0 (no comparar como pseudo-pronóstico +1/+2).
- P0/E0/E1 seleccionan una combinación celda×modo por score agrupado 0, sin ajustar pesos ni presupuesto. Reajuste en cada prefijo con purga de 24 h respecto de la última etiqueta, C0–C2 solo comparación histórica y sin reelección. Mantener P0 sin R28; mezcla `.75 R28+.25 candidato` donde exista. Seleccionar siempre por mismas horas objetivo y píxeles; SSE en float64, clip RH al final, RMSE RH/T/U/V y score cada 3 h UTC. Reportar efectos de historial, espacio e interacción, semanas y exclusión. Gate temprano: >+0,001 vs corto/reducido directo y >+0,001 de blend vs R28 E0/E1, al menos 4/6 semanas y peor exclusión >0 vs corto/reducido directo. Ninguna promoción por historial tardío; cerrar si no cumple. Una semilla, sin búsqueda adicional.

## Resultados: sin promoción

Scores oficiales agrupados: P0/E0/E1 287 horas; C0–C2 327 horas. En cada celda: directo / multihorizonte lead 0 / agregado. Reducido = 60 nodos, completo = 221; mismo tensor y mismo número de parámetros.

| Historial / geografía | P0/E0/E1 | C0–C2 histórico |
|---|---|---|
| Corto / reducida | 0,475186 / 0,478582 / **0,483941** | 0,397571 / 0,395702 / 0,398578 |
| Corto / completa | 0,469917 / 0,474232 / 0,479248 | 0,392669 / 0,388220 / 0,391626 |
| Extendido / reducida | 0,474747 / 0,478207 / 0,482732 | **0,400278** / 0,394177 / 0,396847 |
| Extendido / completa | 0,473171 / 0,475063 / 0,479388 | 0,392685 / 0,393106 / 0,395997 |

- Corto/reducido agregado quedó congelado antes de C0: **+0,008755** vs directo en temprano, **5/6** semanas y peor exclusión **+0,007139**. Su mezcla 25 % E0/E1 fue **0,547008** vs R28 **0,549517**, Δ **−0,002509**: no cumple el umbral. Histórico: **+0,001008** vs directo, **3/6** semanas, peor exclusión **−0,001440**. Su blend **0,487175** pierde **−0,007581** en conjunto y las seis semanas contra R28. Incluso el mejor blend histórico, extendido/reducido directo, fue **0,488278**; no se hizo reelección.
- Para la celda seleccionada, los scores del modelo multihorizonte en objetivos con las tres emisiones (280/326 horas, sin inventar lags) fueron **0,474178 / 0,470896 / 0,465928** temprano y **0,394957 / 0,390566 / 0,369250** histórico, a leads 0/1/2. En agregado histórico la SSE RH/T/U/V fue **87.847.684 / 965.631 / 2.624.706 / 2.152.545**; RMSE **10,4715 / 1,0979 / 1,8100 / 1,6392**. La agregación solo compara orígenes distintos del mismo objetivo; no dice que un pronóstico emitido dos horas antes sea mejor que R28 contemporáneo.
- Efectos factoriales de score por modo (directo/joint/agregado): pasar a grilla completa **−0,003423 / −0,003747 / −0,004019** temprano y **−0,006247 / −0,004277 / −0,003901** histórico. Historia extendida **+0,001408 / +0,000228 / −0,000535** temprano y **+0,001361 / +0,001680 / +0,001320** histórico. Interacción H×S **+0,003693 / +0,001206 / +0,001348** temprano y **−0,002692 / +0,006410 / +0,006102** histórico. No generalizar el efecto espacial a otros encoders o presupuestos; una semilla, cortes históricos reutilizados, sin trazabilidad de emisión real.
- 48 estados comprobados por hash y replay, 39 pruebas dirigidas. Los ocho ajustes de cada corte compartieron **15.268 parámetros**, semilla 30 y **755/1.013/1.343/1.571/1.904/2.216** orígenes según corte, con tripletas exactas y purga de 24 h. **224,3 s** de pared (**200,9 s** sumados de ajuste), **2.421 MiB** RSS pico, **342,1 MiB** pico asignado por PyTorch CUDA. Sin nuevas semillas, GFS posterior, pseudoetiquetado ni consulta de C3/test/leaderboard.

## R28: primera comprobación desde clon limpio

Clon temporal local `--no-hardlinks --single-branch --branch pruebas_steve` de `724f460b5187907e01eec35c75ba606b51096f82`, estado vacío, sin copiar datos, predicciones ni cachés. `python -B -m train.agent_a.round28.run --baseline-only --audit` falla antes de abrir datos: `ModuleNotFoundError: No module named 'train.agent_a.round8'` en `round27/baseline.py:14`. También faltan `train/shared/data.py`, `round26/r3.py`, la fuente R7-B y `.private/experiments/round28/base.json` (que **no** se publicará). El primer hito es inventariar/versionar las dependencias de código autorizadas y hacer que el arranque funcione sin archivos históricos. Después regenerar estados y OOF desde datos oficiales; ver [orden en el PLAN](PLAN.md#r28-desde-cero-dependencias-pendientes). Esta prueba no certifica el ajuste ni el replay en el clon.

## Reproducción local

Desde el workspace histórico (R28 con cachés verificadas). No instala dependencias. CUDA usa `.private/gpu.lock`; no se lanza supervisor. `--audit` recarga estados y repite inferencia/score, no promete reentrenamiento CUDA idéntico. No se modifican `train/shared` ni la app.

```powershell
$env:OPENBLAS_NUM_THREADS='2'; $env:PYTHONIOENCODING='utf-8'
$r30='import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module("train.agent_a.round30.causal",run_name="__main__")'
.\.venv\Scripts\python.exe -B -u -c $r30 --device cuda
.\.venv\Scripts\python.exe -B -u -c $r30 --device cuda --audit
.\.venv\Scripts\python.exe -B -c $r30.Replace('round30.causal','round30.report') --device cuda
```
