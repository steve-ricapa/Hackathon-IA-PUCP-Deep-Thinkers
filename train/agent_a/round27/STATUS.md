# R27 · Dictamen y reproducción

## Control y presupuesto

`CONTROL_R27_PARTIAL` es R26 con R3/R4 reajustados y R7–R17 congelados. Se reconstruye sobre la misma malla de 70×35, a cada tercera hora UTC (111/104/112 horas puntuadas en C0/C1/C2). Scores **0,484261 / 0,499648 / 0,500480**; agrupado **0,494410111**, RMSE RH/T/U/V **8,9543 pp / 0,8449 K / 1,5708 / 1,4061 m/s**. R17 histórico se reproduce en **0,495746645**, pero no es el control del delta. El control parcial no remedia la selección histórica del roster o de los descendientes ni certifica la cadena C. Los prefijos de los correctores contienen OOF P0 (R4-R26) y E0/E1 (proxies A1+rama de R17); no son la misma cadena. Se reporta una sensibilidad sin esos bloques. No es una validación prospectiva independiente.

| Escala | Fracción SSE U/V normalizada gruesa / fina | Δ al corregir grueso | Δ al corregir fino |
|---:|---:|---:|---:|
| 9 km | 75,90 % / 24,10 % | +0,160407 | +0,040563 |
| 15 km | 49,76 % / 50,24 % | +0,091676 | +0,092879 |
| 27 km | 30,93 % / 69,07 % | +0,053070 | +0,140100 |

Son oráculos independientes sobre los residuos; no son sumables. Se conserva el término cruzado porque R16 define ortogonalidad bajo pesos de área, no bajo la SSE oficial. El reporte guarda SSE y conteos por canal y por estrato, autocorrelación solo en pares a distancia horaria exacta y episodios descriptivos no solapados de 24/48/72 h dentro de corte.

El 5 % de celdas-hora de mayor error recoge **42,8–44,3 %** de la SSE de viento según corte; la correlación residual a 3 h es **0,249–0,289 U / 0,282–0,340 V**. No basta para atribuir causalidad a fase o memoria. La SSE total es **1.976.791 U / 1.583.883 V** (unidades cuadradas sumadas sobre 801.150 observaciones por variable). Los oráculos principales H1/H2/H3 reducen respectivamente **10,6/11,8 %**, **0,73/1,08 %** y **39,5/35,9 %** de esas SSE U/V; H3 también reduce RH/T. Esto no se traduce en habilidades causales.

| Escala | SSE gruesa U / V | SSE fina U / V |
|---:|---:|---:|
| 9 km | 1.501.214 / 1.201.798 | 475.574 / 382.085 |
| 15 km | 974.317 / 793.762 | 1.002.466 / 790.117 |
| 27 km | 584.638 / 506.140 | 1.392.142 / 1.077.748 |

## Hipótesis

**H1 — alineamiento.** Backward `B(s+d)`: dₓ>0 consulta al este, no gira U/V ni mueve la topografía. Penalización cuadrática de magnitud/gradiente y penalización de determinante discreto; gradientes positivos en la solución discreta no certifican difeomorfismo continuo. La traducción global aporta **+0,003294** como oráculo, afín **+0,007931**, 2×3 **+0,011984**, 3×4 **+0,018258**. El oráculo restrictivo emparejado con el ridge causal (traslación de anomalía) aporta **+0,002775**; el ridge pierde **−0,000522**, recuperación firmada **−18,8 %**. El oráculo afín de amplitud solo aporta **+0,009100** y traslación+amplitud **+0,011865**. La flexibilidad local puede compensar amplitud y estructura, no solo posición. Mejorar el campo con WRF no prueba que exista un desplazamiento atmosférico identificable desde GFS. No se escaló a RH/T, redes de deformación, ni nuevas semillas.

El spline 3×4 usa 24 coeficientes; mediana **1,31–1,55 km**, p95 **3,98–4,61 km**, determinante discreto mínimo **0,426**. El ridge obtiene R² por eje entre **−0,048 y 0,080**: un ajuste débil del desplazamiento oráculo, no una medida del error de posición real. Resultados comparables para complemento fijado al terreno: solo coarse15, traslación **+0,002364** o spline 2×3 **+0,008387**; anomalía con 2×3 **+0,007808**. Traslaciones U/V separadas **+0,004840** vs compartida **+0,003294**: más grados de libertad rinden más, no prueba de desplazamiento de masas. La traslación compartida por 3 h baja a **+0,002716**.

**H2 — régimen orográfico efectivo.** Se reutilizan ejes geométricos de R14, no su kernel. La barrera se mide por rayos aguas arriba (3–27 km, sin inventar DEM fuera), el bloqueo reduce el viento normal al eje, la canalización pondera la redirección y el proxy térmico solar usa memoria con elapsed time real y decaimiento sin forcing extrapolado en huecos. `q=.2+softplus(η)` es un parámetro efectivo dimensional, no N; la variación espacial viene solo de la geometría, sin perfiles inventados. Oráculos de episodio y transición entre nodos de 6 h: **+0,001044/+0,001450**. Causal **−0,000095**; recuperación firmada **−6,6 %**, sin utilidad. El control de 7 coeficientes usa los mismos campos de origen, no la misma forma funcional. `q` constante, sin memoria, geometría isotrópica/invertida y ejes rotados no superan al baseline; DEM plano es identidad. Jacobiano de rango numérico 7, condición **150–809** según prefijo, pérdida condicional y sensibilidad entre parámetros no apoyan identificar estabilidad atmosférica. El control aleatorio preliminar permutaba gates del mismo corte; se invalidó y reemplazó por muestreo de gates OOF anteriores. No se usó para seleccionar parámetros ni entra en los pronósticos.

**H3 — observabilidad del residual.** Se ajusta un VAR conjunto para `[z,g]`, residual estandarizado y representación PCA de GFS. La proyección de la dinámica hacia el bloque observado de GFS proporciona la innovación; GFS no se reutiliza como control exógeno del mismo VAR. Covarianzas explícitas y actualización Joseph con Cholesky; sin WRF en evaluación causal. El smoother offline consume WRF y es ORACLE. No se aplicó EM ni se llamó N4SID al ajuste directo.

| d | Score oráculo EOF | Score filtro | Δ filtro | Recuperación firmada | Rango | Condición en C0–C2 | NIS medio en C0–C2 (12 PC) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0,523039 | 0,449850 | −0,044560 | −155,6 % | 4 | 3,15–3,55 | 13,60–16,22 |
| 8 | 0,543863 | 0,443090 | −0,051320 | −103,8 % | 8 | 8,02–9,30 | 13,34–15,93 |
| 16 | 0,570220 | 0,437262 | −0,057148 | −75,4 % | 16 | 22,49–45,75 | 13,02–15,53 |
| 32 | 0,600619 | 0,437783 | −0,056627 | −53,3 % | 32 | 237–375 | 12,38–14,84 |

El signo negativo significa que se agregó error, no que se recuperó una fracción positiva. Filtro d=16 sin update: identidad; con update pierde incluso frente a la predicción previa que ya asimiló las horas anteriores; también pierde frente a ridge causal y DMDc reimplementado en las mismas bases. Se probó innovación retrasada 24 h, no un shuffle que reciba futuro. Se reporta el EOF aleatorio y el separado por variables como controles de capacidad; no se re-entrenaron GRU/HMM históricos porque no existe replay homogéneo sobre este residual. No interpretar los EOF como modos físicos ni la covarianza como incertidumbre operativa calibrada.

## Integración y prueba sin proxies

| Variante C0–C2 | Score | RMSE RH/T/U/V | Δ vs control | Semanas + | Peor semana | Peor exclusión | Δ E0/E1 proxy |
|---|---:|---|---:|---:|---:|---:|---:|
| Control | 0,494410 | 8,9543 / 0,8449 / 1,5708 / 1,4061 | 0 | — | — | — | — |
| H1 traslación ridge | 0,493888 | 8,9543 / 0,8449 / 1,5749 / 1,4072 | −0,000522 | 2/6 | −0,001534 | −0,000722 | −0,001598 |
| H2 régimen | 0,494315 | 8,9543 / 0,8449 / 1,5714 / 1,4064 | −0,000095 | 3/6 | −0,000402 | −0,000185 | +0,000148 |
| H3 filtro 4 | 0,449850 | 10,2589 / 0,9075 / 1,6467 / 1,5482 | −0,044560 | 0/6 | −0,068774 | −0,048540 | −0,072484 |
| Mezcla OOF de H1 + H2 + H3(16) | 0,494289 | 8,9612 / 0,8451 / 1,5708 / 1,4063 | −0,000121 | 2/6 | −0,000566 | −0,000218 | +0,000559 (solo E1) |

La mezcla usa proyecciones simplex sobre productos cruzados de correcciones OOF previas (ningún oráculo), gana 22/41, 11/21 y 9/15 ventanas de 24/48/72 h, respectivamente, pero pierde agrupado. Los errores U/V de H1 y H2 correlacionan **0,997 / 0,996**, mientras los de H3 con H1 correlacionan **0,925 / 0,910**: diferencia no equivale a complementariedad. C0/C1/C2 mezcla **0,483893 / 0,500012 / 0,500181**. Sin corrección, **0,494410** sigue siendo el mejor resultado causal de R27 en soporte completo; la mejor variante no idéntica del cribado H2 fue `hour-only-q`, **0,494355**, no promocionable.

Entrenar solo con C0 para C1 y C0+C1 para C2 elimina proxies y acorta historial (no aísla causalmente el efecto de los proxies). H1 **−0,002263**, filtros H3 d=4–32 **−0,080084 a −0,098658**. H2 **+0,000050**, 16/27 días y 3/4 semanas, peor exclusión **+0,000018**; es un contraste de 216 h, **no** una ganancia comparada sobre C0–C2 ni un camino al salto grande.

## Decisión

No escalar a variantes diferenciables, combinaciones de orden H1/H2 ni 3 semillas sin señal. **Sí** a un subespacio diagnóstico ≥ **+0,05** y ≥ **+0,10** (H3); **no** a **+0,15** en ninguno de los tres mecanismos parametrizados. No hay evidencia causal de ninguno de esos saltos. La ganancia ideal de la banda gruesa de 9 km es otra pregunta: sustituye el error con verdad y no atribuye nada a H1/H2/H3. H2 reducido explica poco; H1 tiene una oportunidad modesta que el ridge no recupera; H3 separa estructura representable de observabilidad incierta. No concluimos que GFS sea intrínsecamente incapaz de predecirlo. La siguiente prueba justificada es completar la cadena C y acumular OOF del **mismo modelo**, con una auditoría de qué GFS está disponible en emisión; antes de reabrir H3, verificar transferencia de una regresión contemporánea a los modos gruesos con controles de sesgo y cantidad de historial comparables.

## Coste y alcance del cribado

Generación conjunta en CPU: reconstrucción inicial del control **47,63 s**, H0 **3,35 s**, H1 **200,87 s**, H2 **71,84 s**, H3 **32,87 s**, mezcla **11,12 s**, sensibilidad **24,80 s**. Picos RSS acumulados por proceso, no por etapa aislada: **2.510 MiB** en la ejecución conjunta; VRAM no usada. **206,08 MiB** locales en total; estados causales H1/H2/H3 **2,67 / 0,0013 / 23,87 MiB** sumando cortes/dimensiones, sin contar el control. En H3 el filtro d=16 más decodificación sobre las cinco secuencias tomó **0,449 s** (≈0,30 ms/campo, sin carga ni cálculo de la base). Los tiempos de familia incluyen diagnósticos; no son coste operativo del ensamble completo.

Temporización C2 desde estados recargados, mediana de cinco inferencias del corte: **0,55 / 3,91 / 0,26 ms por campo** para H1/H2/H3(16), respectivamente; incluye geometría o filtro, excluye carga y generación del baseline. Dos hilos BLAS CPU, no comparable a predicción operacional sin precalentar.

Quedaron fuera del cribado: perfiles térmicos verticales, drenaje/saddles reales, un prior de estado inicial por clima, pruebas de más de un alcance de barrera, y modelos neuronales/EM condicionados al gate. La pérdida de identificabilidad se estudió con SVD, sensibilidad y cortes univariados de pérdida a nuisance fijo, no con perfiles nuisance refitados. Los oráculos usan modelos acotados prefijados y no estiman el techo de todos los mecanismos posibles.

## Reproducción y alcance

Python 3.12, NumPy 2.2.6, SciPy 1.18.1, pandas 2.2.3, Torch 2.7.1, Matplotlib 3.10.3. En este entorno SciPy existe en Python 3.12 base, no dentro de `.venv`; se añadió al **final** de `sys.path` para cada comando, sin instalar ni modificar `.venv`:

```powershell
$env:OPENBLAS_NUM_THREADS='2'
.\.venv\Scripts\python.exe -B -c 'import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module("train.agent_a.round27.run",run_name="__main__")' --audit
```

Quitar `--audit` genera artefactos. Se admite una etapa (`baseline`, `alignment`, `terrain_state`, `assimilation`, `integration`, `sensitivity`). En auditoría se reconstruye el baseline desde los archivos históricos, se refitan estados para cotejarlos con su NPZ recargado y se comparan los reportes (tol. absoluta y relativa `1e-7` en JSON). Sin C3 ni test, sin uso de CUDA, sin datos de pronóstico externos; `train/shared` y la app no se tocaron. No es una certificación desde un clon limpio ni de instalación en la app. Se guardan solo localmente figuras, estados y reportes con SHA-256 y soporte temporal; el workspace histórico de solo lectura y el banco R26 siguen siendo dependencias.

La ejecución conjunta y `--audit` concluyeron. Pasaron **21 pruebas dirigidas** (10 de R27, más R16/R17/R25/R26) y se verificaron **37 manifiestos/estados** y tres figuras. No quedaron procesos de experimentación pendientes.

## Git

Alcance autorizado: solo `pruebas_steve` → `deep-thinkers`, R27 y sus entradas de bitácora. No incluir el índice previo de R25, código histórico ajeno a R27, `AGENTS.md`, predicciones, modelos ni archivos ignorados. La revisión del árbol del commit se hace antes del push. El SHA publicado es el devuelto por `git ls-remote --heads deep-thinkers pruebas_steve`, no el del entorno original de entrenamiento (conservado por los manifiestos).
