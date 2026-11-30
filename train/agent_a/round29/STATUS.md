# R29 · Transferencia estructural de WRF a GFS

## Protocolo

Downscaling causal de GFS 27 km a WRF 3 km, RH/T/U/V. Usamos el [plan congelado](PLAN.md) y [antecedentes](REFERENCES.md). H1 usa WRF del prefijo para ajustar y coarse WRF verdadero solo en el **ORÁCULO**. H2 estima `DY` absoluto, no el residual R17: GFS alineado por coordenadas, climatología WRF gruesa, anomalía GFS y corrección aprendida; el GFS alineado **no** es WRF agregado. H3 usa únicamente GFS contemporáneo/pasado, DEM y reloj en inferencia. Se usan lags exactos GFS 1/2 h y coarse 1 h, con sustitución por el actual y máscara si falta. La predicción está definida para huecos sin imputar horas de verificación. El método de campo completo no usa R28 como característica ni target; R28 aparece exclusivamente en el blend fijo.

Las estadísticas fijas son climatologías horarias por prefijo. Ridge y KRR usan campos regionales submuestreados, lags y reloj con escalado de prefijo, y un intercepto espacial fijo que absorbe el DEM constante por ubicación; la CNN recibe DEM explícito. H1 multivariable usa anchura 16 y H1 separada usa cuatro grupos independientes de anchura 8. Las dos CNN tienen diferente número de parámetros; su contraste no es una ablación pura de acoplamiento multivariable. A/B/C/D/E/F tienen igual número de parámetros totales; en B/D se congelan distintos módulos. E usa lift bilineal y no fuerza proyección de la salida fina; la representación de entrada coarse es común. F inyecta la anomalía GFS directa y su tendencia en los canales del decoder además del coarse, sin parámetros adicionales.

Las SSE por escala se expresan en la malla completa, tras dividir cada canal por su escala oficial y **antes de clip**: `coarse + fine + cruzado = total`. La SSE oficial se acumula por canal en unidades físicas, recortando RH **después** del blend. Se calcula luego RMSE por canal y el score, sin promediar scores de cortes. La banda D/P es ortogonal bajo peso de área, no exactamente en la suma oficial sin peso. C0–C2 son comparación histórica reutilizada, no prospectiva. `R28_CACHED_FORWARD` **0,494755839** sigue sin certificar un ajuste autónomo integral desde cero; R17 histórico **0,495746645**, no reemplazado.

## H1: reconstrucción condicional (ORÁCULO)

Score agrupado P0/E0/E1; entre paréntesis, suma SSE fina normalizada de las cuatro variables.

| Método | 9 km | 15 km | 27 km |
|---|---:|---:|---:|
| `PC` | 0,635115 (415.551) | 0,398677 (1.175.758) | 0,227104 (2.000.711) |
| Bilineal ordinaria | 0,622461 (291.151) | 0,450232 (792.270) | 0,243150 (1.685.383) |
| Bilineal compatible con D | 0,691480 (291.151) | 0,497901 (792.270) | 0,283233 (1.685.383) |
| `PC+F_clima` | 0,768027 (166.248) | 0,669765 (342.187) | 0,604383 (487.603) |
| Ridge | 0,784843 (142.735) | 0,710213 (263.449) | 0,652019 (379.400) |
| KRR | 0,790899 (134.674) | **0,715262 (253.623)** | **0,661463 (357.148)** |
| CNN conjunta | **0,796707 (126.009)** | 0,710135 (261.635) | 0,626157 (432.995) |
| CNN por variable | 0,795549 (128.110) | 0,704983 (273.275) | 0,624545 (440.560) |

La CNN conjunta reduce **24,2/23,5/11,2 %** de la SSE fina de la climatología a 9/15/27 km. Bilineal ordinaria añade SSE gruesa (153.226/170.060/211.994) que la reconstrucción compatible elimina sin cambiar su SSE fina. El oráculo a 9 km contiene mucho más WRF observado que a 27 km: comparar scores entre escalas no identifica capacidad operacional.

## H2: coarse absoluto desde GFS (CAUSAL)

SSE gruesa acumulada P0/E0/E1, luego score del campo **solo** `P C_hat` sin cierre fino. Su SSE fina incluye toda la parte fina no estimada. `D GFS` es solo el diagnóstico de usar GFS interpolado sin calibrar.

| Método | 9 km SSE / score | 15 km SSE / score | 27 km SSE / score |
|---|---:|---:|---:|
| Clima DY | 832.890 / 0,345166 | 656.953 / 0,220183 | 511.536 / 0,106592 |
| `D GFS` | 2.823.998 / 0,006305 | 2.105.909 / 0,000263 | 1.433.913 / −0,018853 |
| Ridge | 625.995 / 0,406470 | 454.504 / 0,270108 | 317.442 / 0,149177 |
| KRR | **588.631 / 0,416180** | **430.769 / 0,275210** | **302.083 / 0,151990** |
| CNN OOF | 613.371 / 0,409731 | 444.432 / 0,272926 | 312.629 / 0,150959 |

La regla congelada seleccionó **27 km** por menor SSE absoluta del error proyectado de la CNN en P0/E0/E1. La comparación de esa SSE entre escalas tiene una limitación: la banda gruesa más estrecha suele acumular menos energía por construcción. No es una selección por score final ni evidencia de que los cuellos a 9/15 km tengan peor transferencia. Se mantiene la CNN para el contraste de adaptación conjunta. D usa el banco cronológico de CNN, con un bloque de arranque S0 no puntuado y con historia coarse restringida al mismo modelo fuente cuando cruza un límite de bloque.

## H3/H4: comparación operativa temprana

P0/E0/E1, **287 horas puntuadas**. La columna blend solo incluye E0/E1: R28 no tiene campo comparable en P0. No se usa ningún resultado histórico C0–C2 para la decisión de ampliar.

| Variante | Score | Δ vs A | Blend con R28 | Δ blend vs R28 | SSE gruesa/fina a 27 km |
|---|---:|---:|---:|---:|---:|
| A, desde cero | 0,487201 | 0 | 0,546841 | −0,002675 | 316.999 / 469.988 |
| B, congelado | 0,486773 | −0,000427 | 0,546690 | −0,002826 | 314.898 / 472.460 |
| C, preentrenado + ajuste | 0,488250 | +0,001049 | 0,546887 | −0,002630 | 317.641 / 465.737 |
| D, coarse OOF | 0,488028 | +0,000827 | 0,547586 | −0,001930 | 312.629 / 474.525 |
| E, sin proyección fina | 0,491165 | +0,003965 | 0,547232 | −0,002284 | 307.423 / 468.439 |
| F, conexión GFS directa | 0,488987 | +0,001787 | 0,546907 | −0,002610 | 316.198 / 465.003 |
| A+, calentamiento GFS | 0,488116 | +0,000916 | 0,546997 | −0,002520 | 317.956 / 466.115 |
| C-match, soporte de D | 0,478199 | −0,009002 | 0,546988 | −0,002529 | 340.961 / 472.888 |
| C-aux, multiescala | 0,488250 | +0,001049 | 0,546887 | −0,002630 | 317.641 / 465.737 |

C−A: **+0,001353/+0,000467/+0,001468** por corte, **5/6** semanas, peor exclusión **+0,000866**. Baja SSE fina **4.251** y sube SSE gruesa **642**; SSE oficial por RH/T/U/V de **56.118.172/545.153/1.811.288/1.388.600** a **56.093.045/543.811/1.803.687/1.378.989**. Contra A+ la ventaja es **+0,000133**, solo **3/6** semanas y peor exclusión **−0,000226**; no supera el requisito de +0,001, por lo que **no se amplía**. F−C **+0,000737**: sugiere que comprimir toda la entrada GFS al coarse puede perder señal útil, no una imposibilidad intrínseca del coarse. E supera A sin WRF preentrenado y tampoco mejora la mezcla. D−C-match **+0,009829**, pero no es un contraste aislado de OOF: D también dispone de un encoder entrenado sobre todo el prefijo y congelado, frente al encoder que C-match entrena con menos filas. D−C de prefijo completo **−0,000222**.

Con coarse de C fijado, `clima-fine` **0,481760**, detalle perfecto **0,669267** (**ORÁCULO**), C recupera **3,46 %** de ese beneficio; A recupera **2,78 %** en su propio coarse. C sustituido por coarse verdadero y con su mismo decoder **0,623348** (**ORÁCULO**). La mejora de C frente a A recupera solo **0,58 %** del oráculo fino con coarse de A fijado (es una escala de magnitud, no una atribución exacta a fine: C también cambia coarse). No se suman ganancias de oráculos.

H4 mantuvo parámetros, estados iniciales y actualizaciones. C-aux−C **−0,000000191**. Como los errores auxiliares son las dos partes del mismo error final, `L_final = L_coarse + L_fine + cruzado`. Con pesos iguales `.25`, `L_aux_total = 1,25 L_final − .25 cruzado`; con término cruzado diminuto y AdamW, casi solo se reescala el gradiente. Este negativo no descarta otros pesos o cabezas supervisadas independientes; no se ajustaron después de ver el resultado.

## Comparación histórica C0–C2 (327 horas; 111/104/112)

| Variante | SSE gruesa/fina a 27 km | RMSE RH/T/U/V | Score | Δ vs A | Blend con R28 | Δ blend vs R28 |
|---|---:|---|---:|---:|---:|---:|
| A | 434.502 / 745.910 | 10,7888 / 1,0509 / 1,7775 / 1,6069 | 0,408034 | 0 | 0,487962 | −0,006794 |
| B | 433.330 / 739.144 | 10,8213 / 1,0516 / 1,7755 / 1,5929 | 0,409496 | +0,001463 | 0,487964 | −0,006792 |
| C | 436.527 / 724.754 | 10,7858 / 1,0422 / 1,7734 / 1,5831 | 0,412357 | +0,004323 | 0,488047 | −0,006709 |
| D | 411.773 / 740.291 | 10,5231 / 1,0292 / 1,7721 / 1,5888 | 0,415944 | +0,007911 | 0,489453 | −0,005303 |
| E | 425.489 / 754.108 | 10,5314 / 1,0468 / 1,7804 / 1,6179 | 0,409476 | +0,001443 | 0,488531 | −0,006225 |
| F | 437.970 / 728.539 | 10,7720 / 1,0357 / 1,7832 / 1,5902 | 0,411513 | +0,003479 | 0,487998 | −0,006758 |
| A+ | 438.341 / 739.198 | 10,7423 / 1,0504 / 1,7814 / 1,6018 | 0,408787 | +0,000753 | 0,487863 | −0,006893 |
| C-match | 430.940 / 722.202 | 10,4086 / 1,0478 / 1,7759 / 1,5810 | 0,415419 | +0,007386 | 0,488493 | −0,006263 |
| C-aux | 436.531 / 724.756 | 10,7858 / 1,0422 / 1,7734 / 1,5831 | 0,412356 | +0,004322 | 0,488046 | −0,006710 |

SSE oficial A→C (RH/T/U/V) **93.252.525/884.798/2.531.150/2.068.718 → 93.200.578/870.150/2.519.460/2.007.838**. C−A por corte **+0,004330/+0,010773/−0,001453**; **4/6** semanas, peor exclusión **+0,002515**. C−A+ **+0,003571**, **5/6** semanas, peor exclusión **+0,001759**. Intervalos descriptivos de bootstrap pareado de 72 h, estratificado por corte: C−A en temprano **[−0,000015, +0,001944]** e histórico **[+0,002037, +0,006361]**; C−A+ **[−0,000522, +0,000709]** y **[+0,000882, +0,005846]**. Estos intervalos no capturan incertidumbre entre semillas ni hacen confirmatorio un conjunto reutilizado. F−C invierte signo (**−0,000844**) y D−C-match cae a **+0,000525** (peor exclusión **−0,000602**). C-aux−C **−0,000001210**. Incluso el mejor blend histórico pierde **−0,005303**; ningún reemplazo supera R28.

| Escala | SSE gruesa/fina A (histórico) | SSE gruesa/fina C (histórico) | SSE gruesa/fina A (temprano) | SSE gruesa/fina C (temprano) |
|---|---:|---:|---:|---:|
| 9 km | 924.820 / 255.592 | 908.912 / 252.369 | 620.617 / 166.369 | 617.530 / 165.848 |
| 15 km | 641.196 / 539.213 | 632.571 / 528.708 | 446.977 / 340.010 | 446.063 / 337.315 |
| 27 km | 434.502 / 745.910 | 436.527 / 724.754 | 316.999 / 469.988 | 317.641 / 465.737 |

A 27 km, el detalle de C desde GFS recupera **11,42 %** (`0,383759→0,412357` de un oráculo de **0,634199**, coarse predicho fijo). El decoder C recibe coarse verdadero en otro oráculo y da **0,551262**, no aditivo. En H1 histórico, CNN conjunta alcanza **0,769950/0,662514/0,557510** con coarse verdadero (9/15/27 km); la mejor estadística alcanza **0,777955/0,696715/0,635960**. En H2 histórico ridge supera a CNN en SSE gruesa a las tres escalas: **775.198/543.349/364.714** vs **930.099/639.205/411.773**. Los resultados completos por corte, coordenadas, SSE por canal, RMSE y métricas de mezcla se reproducen localmente con el verificador.

**Decisión:** no promover R29, no ampliar semillas ni reoptimizar. Se aprende estructura fina a partir del WRF reducido y hay una mejora frente a A, sobre todo en el tramo histórico. La ventaja temprana frente al control de presupuesto no distingue de forma fiable el preentrenamiento WRF de dedicar más actualizaciones a GFS. Queda una brecha importante entre el coarse observado (oráculo) y el coarse que estos modelos consiguen estimar. No demuestra que GFS carezca de esa información ni un límite irreducible.

## Verificación y coste

- **111 estados ajustados** y **21 bloques coarse OOF** verificados por SHA-256 y cronología; entrenamiento, inferencia, recarga y replay completos. Se cotejaron **36 pruebas dirigidas**. Prefijos P0/E0/E1/C0/C1/C2 **761/1.047/1.381/1.616/1.951/2.263** horas; soporte de ajuste de D y C-match **263/549/883/1.118/1.453/1.765**. C, A y C-aux comparten pasos GFS; A+ y C igualan pasos del calentamiento. El encoder D usa `DY` de prefijo y sus entradas de ajuste para el decoder se emiten desde modelos anteriores.
- Máximos `DP−I`, `D(F)` y reconstrucción del campo: **6,10×10⁻⁵ / 6,07×10⁻⁵ / 4,58×10⁻⁵** en tensores `float32`; referencia R16 en `float64` por debajo de **1,5×10⁻¹³**. `D(F_hat)` máximo **5,23×10⁻⁵** antes del clip, excluyendo E. C reprodujo sus primeras 12 horas de cada corte sin cambio tras recarga y perturbación del GFS posterior. Ocho de 614 horas puntuadas carecían de lag 1 o 2; C y A emitieron pronósticos válidos, pero C perdió en ese subconjunto (`0,673059` vs `0,683993`), muy pequeño y de regímenes distintos; no es una prueba concluyente de robustez a huecos.
- **1.887 s** de tiempo de ajuste neural acumulado de los 111 jobs, **1.971 MiB** RSS pico de proceso, **359,4 MiB** pico de tensores CUDA asignados por PyTorch (no memoria total del driver), **26,2 MiB** de artefactos privados. RTX 2060 Max-Q, Python 3.12.3, PyTorch 2.7.1/cu126, NumPy 2.2.6 y SciPy 1.18.1. H1 conjunta **4.420** parámetros, H1 separada **4.708**, H2 CNN **5.140**, H3 **9.560** totales (B entrena 5.140, D 4.420). Acumulados por seis cortes, solo H3: A **165 s**, B **155 s**, C **163 s** más preentrenamiento WRF compartido, D **45 s** más H2 y preentrenamiento compartidos, E **161 s**, F **166 s**, A+ **232 s**, C-match **111 s**, C-aux **170 s**. El ajuste completo se reanudó desde estados verificados tras un error de codificación de la consola al imprimir el gate (sin cambiar código ni entrenamiento); **1.352 s** del tramo reanudado, no tiempo extremo a extremo de un ajuste limpio.

## Reproducción

Desde el workspace histórico con datos oficiales y cachés R28 comprobadas. No se instala nada. Los entrenamientos CUDA y el replay reutilizan `.private/gpu.lock`; no se modificó el supervisor ni `train/shared`. Semilla `0`, selección sin C0–C2. Un primer smoke de S0 detectó que una tolerancia `5e-6` no cubría `float32` con T normalizada absoluta (~140); se corrigió a `1e-4`, sin cambiar operador, datos ni hiperparámetros. El smoke queda separado; el contraste analizado se ejecutó con una sola versión.

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
$r29 = 'import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module("train.agent_a.round29.run",run_name="__main__")'
.\.venv\Scripts\python.exe -B -u -c $r29
.\.venv\Scripts\python.exe -B -u -c $r29 --audit
.\.venv\Scripts\python.exe -B -c $r29.Replace('round29.run', 'round29.verify')
```

El replay relee los estados de los modelos, regenera el coarse OOF y las inferencias, vuelve a ajustar los candidatos estadísticos y comprueba los scores registrados; no afirma reproducibilidad independiente del ajuste CUDA en otro equipo. `verify.py` agrega RMSE, SSE, semanas y diagnósticos de coste. No se publican campos, pesos o informes privados con métricas horarias. No se evaluó C3, `test.npz`, leaderboard ni se hicieron envíos.
