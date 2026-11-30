# Bitácora técnica — Deep Thinkers

[Estado y protocolo](#estado-y-protocolo) · [Steve](#avances-de-steve) · [Jean](#avances-de-jean-terrazo) · [Registro activo](#registro-de-investigaciones-en-curso) · [Papers](#índice-de-papers) · [Pendientes](#obstáculos-y-próximas-decisiones)

## Estado y protocolo

| Referencia | Score | Alcance |
|---|---:|---|
| Steve — `r17-local-privileged` | **0,495746645** | Campeón local causal, C0–C2; cortes **0,483136 / 0,503419 / 0,502011**. RMSE RH/T/U/V: **8,9173 % / 0,8388 K / 1,5702 / 1,4046 m/s**. |
| Steve — R18 TSVD | 0,495963537 | Mejor screening C0–C2; **no promovido**: pierde E1 y una exclusión semanal del proxy. |
| Jean — v10 | **0,49550** | Mejor público documentado del equipo en [train/README.md](train/README.md); sin verificación independiente en esta revisión. No equivale a C0–C2. |
| Historial Steve/equipo — R4 (`oof-0.25`) | 0,47743 | Público histórico del linaje de Steve; no es el máximo público del equipo. |

**Objetivo:** GFS 27 km → WRF 3 km, híbrido con mejora temporal robusta hacia 0,500 local. El problema físico no es una mera interpolación: WRF integra un estado con forzamiento y condiciones iniciales y de frontera; relieve, circulación y escalas subgrilla pueden no ser observables desde las variables entregadas. P01 documenta el origen, no el calendario exacto de la serie reprocesada.

**Protocolo Steve.** UTC, extremos derechos excluidos. C0: 5–19 mayo; C1: 19 mayo–2 junio; C2: 2–16 junio; C3 histórico: 16 junio–1 julio de 2024. C0–C2 tienen 111/104/112 horas puntuadas. Puntuar cada tres horas UTC, acumular SSE y conteos antes de sacar RMSE, y calcular `1 − mean(RMSE / [25.360, 2.0652, 2.6776, 2.0876])` en orden RH/T/U/V. Acotar RH después de la mezcla física. E0/E1 (7–21 abril / 21 abril–5 mayo) son **proxies A1+rama**, no replay exacto de R4/R7. C3 histórico no es independiente; no reabrir sin autorización.

**Comparación y privacidad.** Misma máscara, píxeles, prefijos, control pareado, desglose semanal y exclusión de una semana; si procede, confirmar en proxies y promediar predicciones de semillas, no scores. Ajustar transformaciones solo en el prefijo y las correcciones solo con errores cronológicos OOF (fuera de muestra). Separar oráculos de pronósticos. Usar solo datos oficiales; sin APIs de inferencia, datos o pesos externos, GFS futuro ni acceso a test para la línea causal. Consultar bibliografía no habilita incorporar sus datos o pesos. No compartir artefactos privados. No usar el leaderboard para seleccionar modelos de desarrollo.

## Avances de Steve

Cada ID es una ronda o familia auditada; no representa el número de ajustes individuales. **Promovido** significa promovido en su etapa, no campeón actual. **ND**: no se encontró una cifra pareada verificable para esa afirmación. Salvo indicación, las rondas R7 en adelante usan C0–C2; las cifras públicas e históricas se etiquetan. El código local y los manifiestos pueden no estar presentes en un clon limpio.

### R1–R9: redes, ensambles y residual físico

| ID | Hipótesis, fundamento y técnica | Control → resultado | Estado y fuente |
|---|---|---|---|
| R01 | Convolución, saltos U-Net y atención por ventanas Swin para transferir contexto GFS al campo fino (P06/P07, contexto). | Starter → alternativas iniciales A1 **0,416882** y A2 **0,434409** (media de C1/C2 archivada, no SSE agrupado); el balance histórico favoreció al starter. | Descartado como reemplazo; `train/agent_a/models.py`, `spatial-v1/frozen.json` en el archivo local de A. |
| R02 | Cambios al starter CNN y ensamble A+B para reducir varianza. | C1–C2: A control 3 semillas **0,454516** → A finalista **0,454552**, A+B **0,456384**; en C3 histórico A+B **0,449105** vs A control **0,451100**. | Descartado como mejora estable; `train/agent_a/round2`, `integration/report.json`. |
| R03 | Ajustes CNN, promedio de semillas y mezcla regularizada por variable con miembros EOF. | C1–C2: starter 3 semillas **0,454516**, mezcla igual **0,468369** → mezcla regularizada **0,482258** en desarrollo; público **0,47587**. | Promovido histórico para envío; `train/agent_a/round3`, `integration/report.json`. La cifra de desarrollo no es confirmación independiente. |
| R04 | Corregir U/V por píxel con ridge sobre errores OOF de R3, GFS causal y mezcla fija de 0,25. | R3 **0,47587** → **0,47743** (ambos públicos); RH/T intactos. | Promovido histórico; [reproducción R4/R5](train/agent_a/round6/README.md), archivo histórico B de solo lectura. |
| R05 | Mapear coeficientes DCT de GFS (8×8) a WRF (24×16), ridge y mezcla U/V de 0,20. | R4 congelado → mejora en desarrollo pero pierde todos los bloques del C3 histórico; ND aquí para el agrupado. | Descartado; mismo README y archivo B. El segundo envío fue R4, no R5. |
| R06 | Receptividad LOCAL/GLOBAL/HYBRID y capacidad, con R4 fijo; cribado causal. | R4 → LOCAL individual **0,438271**; no hubo reemplazo confirmado. No comparar esa cifra local con el público de R4. | Descartado; `train.agent_a.round6.report`, `screen.json`. |
| R07 | FNO de bajo rango, refinamiento sobre WRF y peso a horas puntuables; rama Fourier inspirada en el operador, no FNO completo (P08, contexto). | CNN **0,440589 / 0,434759 / 0,434750** → FNO **0,439969 / 0,434389 / 0,436856**; no desplazó a R4. | Descartado; [R7](train/agent_a/round7/README.md), `55d4d9a`, `screen.json`. |
| R08 | Aprender el residual A1 respecto a `B = GFS alineado + climatología WRF − climatología GFS` por hora; mezclar con R4. | R4 → P1 **0,484537**, P2 **0,484909**; C3 histórico **0,472606 / 0,472909**. P1 mezcla A1 al 50 %; P2 añade delta de V. | Promovido en la línea local; `train/agent_a/round8`. CSV P1 verificado; para P2, manifiesto verificado pero no CSV exacto. |
| R09 | Usar una rama neuronal residual como fuente complementaria; `P2 + 0,25 × (branch_mean3 − P2)` en U/V. | P2 **0,484909** → **0,485894**; C3 histórico **0,473847**. | Promovido histórico local; `train/agent_a/round9`, `FROZEN.json`. |

**R1:** archivo identificado como `spatial-v1`. La numeración de esta entrada reconstruye el antecedente inicial; no hay un directorio `round1` separado. No confundir Swin con ConvLSTM ni con los GRU posteriores.

### R10–R20: estructura, física y validación temporal

| ID | Hipótesis, fundamento y técnica | Control → resultado | Estado y fuente |
|---|---|---|---|
| R10 | Análogos ponderados por similitud meteorológica, PLS supervisado para detalle, KRR/MKL cronológico y ocho kernels locales; vapor/T, gradientes y deformación como vistas. | R9 **0,485894** → `r10-regional-balanced` **0,495067**. | Promovido; `round10/{analog,pls,mkl,local_kernels}.py`, `best_config.json`. |
| R11 | EOF/PCA de salida, KRR/MLP en coeficientes y decoder fijo vs entrenable; GRU continuo vs reiniciado para memoria. | R10 **0,495067** → KRR mejor al 50 % **0,492899**; GRU continuo **+0,001519** vs reinicio, no vs campeón. | Descartado; `round11/{run,memory}.py`, `result.json`. El oráculo de proyección no es un techo informacional. |
| R12 | Tendencias causales locales de 6 h en U/V y resúmenes de 12 h en RH/T amplían la similitud temporal; contrastes con GRU e histéresis. | R10 **0,495067** → **0,495461**, gana seis semanas, proxy E0/E1 y tres bases pareadas. | Promovido; `round12/run.py`, `best_config.json`. |
| R13a | GLS con blanqueo AR de errores OOF: estimar con `Σ⁻¹` en vez de identidad (P09, contexto). | R12 **0,495461**; contra ridge, **+0,000240** con λ distintos, solo **+0,000003** a λ común y exclusión negativa. | Descartado; `round13`, informes GLS. |
| R13b | Acoplar salidas con kernel separable/covarianza cruzada y aproximación Nyström; relacionado con GP multisalida, **no** un GP probabilístico calibrado (P10, contexto). | R12 **0,495461**; con 512 anclas, cruzado **−0,000020** vs diagonal; ninguno supera R12. | Descartado; `round13`, informes multisalida. |
| R13c | Grafo: penalizar diferencias entre celdas vecinas mediante Laplaciano ponderado por relieve. CP: factorizar el operador tensorial en suma de términos de rango uno (P11, contexto). | Grafo geográfico/relieve no gana a ridge al 50 % ni a R12. CP rango 32 pierde a regresión de rango reducido (RRR); ND para score CP. | Descartado; `round13`, `STATUS.md`. |
| R14a | Flujo–relieve: ascenso `u∂xz + v∂yz`, pendientes, curvatura direccional y rugosidad modulada por velocidad en los ocho kernels. | R12 **0,495461** → **0,495691**, seis semanas positivas y **+0,000081** en proxy temprano; RH/T intactos. | Promovido; `round14/{physics,views,run}.py`. |
| R14b | ¿Ayudan rotación valle, confinamiento, barreras, solar, vapor, advección o regiones adaptativas? | Rotación fija equivalente, confinamiento perjudica, barrera direccional pierde al control isotrópico. Relieve+advección **0,495722** vs **0,495691**, sin estabilidad incremental temprana. | Descartado; `round14`, `combined-screen.json` y `STATUS.md`. |
| R15 | Correctores ridge/PLS/KRR en errores genuinamente OOF; pesar por riesgo, desacuerdo o escala. | R14 **0,495691**; control horario **+0,000049** sin estabilidad, candidatos exactos H2 pierden C1/C2. Riesgo predice magnitud (`r≈0,84–0,89`), no dirección útil. | Descartado; `round15/{run,followup}.py`, `STATUS.md`. |
| R16 | Separación conservativa `D(P(C))=C`, detalle con `D(F)=0`; jerarquía grueso→fino y transformaciones termodinámicas. | R14 **0,495691** → mejor reemplazo fino **0,494918**, pierde seis semanas. Contexto grueso OOF pierde frente a GFS pareado; integración termodinámica agrava sesgo RH de C1. | Descartado; `round16`, `STATUS.md`. |
| R17a | Información privilegiada: distancia de Mahalanobis PSD supervisada con descriptores WRF de prefijo, solo GFS en inferencia; reemplaza vista PLS local (P03). | R14 **0,495691** → **0,495747**; **+0,000017** vs métrica supervisada por objetivo directo; positivas las exclusiones, proxies y tres bases. | **Promovido vigente**; `round17/local.py`, `local-confirmation.json`. |
| R17b | Mixture of Experts, puerta suave por régimen, HMM causal y estudiante auxiliar (P12, contexto). | Puerta WRF log-loss/Brier **0,110/0,051** vs horario **0,221/0,112**; oráculo suave **0,488514** vs inferido **0,487893**, al 50 %, ambos bajo R14; HMM perjudica. | Descartado; `round17/{run,model}.py`, reportes de régimen y oráculo; sin escalar a EM. |
| R18 | Filtrar autovalores del Gram a grados de libertad pareados: ridge, TSVD, Tikhonov iterado, Landweber y CG/KPLS; también KPCA y contrastes de vistas (P04/P05). | R17 **0,495747** → TSVD **0,495964**; E0/E1 **+0,000105/−0,000056**, peor exclusión del proxy **−0,000107**. KPLS/KPCA no superan a R17. | Descartado; `round18/{run,spectral,confirm}.py`. Curvas de historial retomadas en R20; ajuste conjunto entrada/salida pendiente. |
| R19 | DMDc en EOF, `sₜ=A sₜ₋₁+B xₜ`, contracción de A, trayectorias aguas arriba y forzamiento no lineal pequeño (P01/P02). | R17 **0,495747** → mejor **0,490316** al 50 % y **0,477402** al 100 %. Trayectorias **+0,000718** vs ventanas fijas; no lineal **+0,000022** vs DMDc subgrilla. | Descartado con las entradas actuales; `round19/{run,refine,stress}.py`. |
| R20a | Aprender por punto–hora; ridge/GAM global, regional y parcialmente compartido, y boosting somero. | GAM regional **0,467454** → compartido **0,459714** (50 % con R17); ajuste parcial tampoco gana al regional. Solo RH/T **0,481512**; solo U/V **0,481586**. | Descartado; `round20/{run,spatial}.py`, `pilot-report.json`. B2 ya usaba LightGBM punto–hora. |
| R20b | Análogos entre ubicaciones con distancia meteorología–relieve, máximo un vecino por bloque de 48 h; probar media y ajuste lineal. | Misma ubicación **0,481897** → otra **0,448004**; mezcla con 25 % donantes **0,478221** (todos al 50 % con R17). Lineal local no mejora la mejor media. | Descartado; `round20/follow.py`, `follow-report.json`. |
| R20c | Separar cantidad de episodios de densidad espacial; estandarizar residual ponderando la pérdida física. | 64→128→256 píxeles/h: **0,459714→0,459830→0,459878**; estandarizar a 128: **0,461989** (+0,002159 pareado). R17, solo kernel reajustado: **0,470162 / 0,485829 / 0,489446 / 0,495747** con 25/50/75/100 % del historial. | Descartado como sustituto; `round20/{history,follow,summary}.py`. El GAM empeoró con más semanas antiguas; el resto del ensamble R17 se mantuvo fijo. |
| R21 | Se mencionó el identificador, pero no se localizó código, reporte o manifiesto de ejecución en los archivos e historial inspeccionados. | ND; no se registra como ejecutado. | Inconcluso documental; pedir referencia si existe en otro entorno. |
| S-P1 | ConvLSTM: compuertas convolucionales para memoria espacial (P13). DeepESD: CNN para downscaling estadístico de proyecciones (P14). | Sin control o score propio identificado; GRU, CNN y DMDc previos no son estas implementaciones. | Pendiente de verificar o investigar; no abrir otra arquitectura por analogía. |

### R27: alineamiento, régimen orográfico latente y asimilación reducida

- **H0:** `CONTROL_R27_PARTIAL` reprodujo **0,494410111** y R17 histórico **0,495746645**. Con D/P de R16, SSE U/V normalizada gruesa/fina **75,90/24,10 %**, **49,76/50,24 %**, **30,93/69,07 %** a 9/15/27 km. Oráculos grueso/fino: **+0,160407/+0,040563**, **+0,091676/+0,092879**, **+0,053070/+0,140100**. Son reemplazos perfectos con WRF de evaluación, no mecanismos inferibles ni sumables. Se leyó únicamente el prefijo permitido de los campos oficiales. [Protocolo](train/agent_a/round27/PLAN.md).
- **H1, cribado CPU:** Ravela et al. inspira deformación explícita de U/V `B(s+d)`, no asimilación operacional. Traslación, afín, spline 2×3 y 3×4: **+0,003294 / +0,007931 / +0,011984 / +0,018258** ORACLE; amplitud sola **+0,009100**, traslación más amplitud **+0,011865**. La dirección aleatoria de igual norma, inversión, suavizado sin deformar y lag causal pierden. Ridge causal de traslación de anomalía: **−0,000522** (15/41 episodios de 24 h; peor exclusión **−0,000722**); no se escala. Un oráculo de deformación flexible no identifica por sí solo un error de posición. Cribado inicial **209,94 s**, pico **2.045 MiB**.
- **H2, cribado CPU:** Ross et al. y Reinecke–Durran inspiran una mezcla acotada con `q=.2+softplus(η)`, perfil DEM aguas arriba y relajación solar `exp(−Δt/τ)`; no se observa N. Oráculo de episodio **+0,001044**, nodos suaves **+0,001450**. Regla causal **−0,000095** (17/41 episodios, peor exclusión **−0,000185**), igual capacidad **−0,000148** y DEM plano **0**. El Jacobiano tiene siete direcciones numéricas, pero condición **150–809** y parámetros variables por prefijo: no evidencia de identificación física ni prioridad de ampliación. Cribado inicial **81,86 s**, pico **1.806 MiB**.
- **H3, cribado CPU:** Mou, Smith y Chen y Tandeo, Ailliot y Sévellec inspiran el contraste. EOF residual conjunto en escalas del score y VAR con PC de GFS; `A^Δt`, acumulación de Q y actualización Joseph solo con GFS. Oráculo de proyección d=4/8/16/32 **+0,028629/+0,049453/+0,075810/+0,106209**. Filtros causales **−0,044560/−0,051320/−0,057148/−0,056627**; ninguno gana un episodio 24 h en C0–C2. A d=16, sin update es identidad, solo pasado **−0,051948**, ridge contemporáneo **−0,039421**, DMDc pareado **−0,035027**. Rango 32 completo en el modelo estimado, condición **237–375**, no garantiza recuperar WRF. Base aleatoria d=16 **+0,000339** ORACLE; separación de variables **+0,067535** ORACLE, inferior al EOF conjunto de igual tamaño. Hay estructura residual de baja dimensión, no evidencia de que este filtro recupere su estado desde GFS. Cribado inicial **30,79 s**, pico **2.548 MiB**.
- **Integración y decisión:** mezcla simplex sobre correcciones OOF anteriores **0,494289** (RMSE **8,9612/0,8451/1,5708/1,4063**, 2/6 semanas, peor exclusión **−0,000218**); gana 22/41 ventanas de 24 h, pero no el agrupado. Sensibilidad sin proxies, C1–C2, H1 **−0,002263**, H2 **+0,000050**, H3 **−0,080084 a −0,098658**. Menos historia y base más homogénea cambian juntos; no se atribuye el efecto a un solo factor. No hay ganancia estable en soporte completo, no se promueve ni se abren más semillas. H3 sí tiene potencial diagnóstico >+0,10, no causal; el oráculo grueso de 9 km no es un mecanismo. Se prioriza terminar C y conseguir OOF homogéneos antes de volver a intentar una estimación del estado. [Informe y comandos](train/agent_a/round27/STATUS.md) · [referencias](train/agent_a/round27/REFERENCES.md).

### Reproducción de Steve

Ejecutar desde la raíz con el entorno, código local y artefactos ya verificados. Sustituir `python` por el intérprete del entorno. Los paths `roundXX/` de las tablas son relativos a `train/agent_a/`; reportes y punteros se guardan en el archivo experimental local de cada ronda. Un comando histórico no autoriza entrenar, consultar test o lanzar un envío.

| Rondas | Comando o límite |
|---|---|
| R1–R3 | `spatial-v1/frozen.json`, `round2/integration/report.json`, `round3/integration/report.json`; sin replay integral validado para esta entrega. |
| R4–R7 | `python -B -m train.agent_a.round6.competitive verify` para la receta histórica, véase README antes de usar; `python -B -m train.agent_a.round6.report` y `python -B -m train.agent_a.round7.report` para los contrastes. |
| R8–R10 | `python -B -m train.agent_a.round9.audit`; R8 en su README local; `python -B -m train.agent_a.round10.run status` inspecciona el estado (no reproduce métricas). |
| R11–R14 | `python -B -m train.agent_a.round11.run audit`; `python -B -m train.agent_a.round12.freeze`; `python -B -m train.agent_a.round13.run audit`; `python -B -m train.agent_a.round14.freeze`. |
| R15–R18 | `python -B -m train.agent_a.round15.run --audit`; `python -B -m train.agent_a.round16.run --audit diagnostic hierarchy hierarchy15 vapor vapor-exact objective penalty`; `python -B -m train.agent_a.round17.freeze`; `python -B -m train.agent_a.round18.confirm --audit`. |
| R19–R20 | `python -B -m train.agent_a.round19.run --audit` (también `refine --audit`, `stress --audit`); `python -B -m train.agent_a.round20.run pilot --audit` (también `follow`, `history`); `python -B -m train.agent_a.round20.summary --audit`. |

## Avances de Jean Terrazo

El commit `aee8247` introduce v10; `fa5ec04` integra el PR #1 desde `modelo-v10`. Fuentes: [receta y resultados públicos](train/README.md), [notebook de entrega](train/submission_notebook.ipynb), [v7](train/experimentos_v7.ipynb), [v8](train/experimentos_v8.ipynb), [modelo](app/model.py), [ventanas y métrica](app/common.py), [checkpoint](models/README.md). Los notebooks no identifican papers utilizados; P06/P15/P16 son bibliografía contextual, no atribuciones a Jean.

| ID | Cambio documentado | Kaggle público reportado | Estado |
|---|---|---:|---|
| J01 | v1: tres U-Net causales y tres CNN starter; residual respecto de base bilineal corregida o climatología. | 0,48125 | Histórico. |
| J02 | v2: ventanas con `t+1,t+2`, ancho 64 y ensamble 5+5. | 0,48486 | Histórico; no aísla el efecto de las ventanas. |
| J03 | v3: mezcla de anchos 128, entrenamientos de 20 épocas y ponderación por recencia en algunos miembros. v4: sin resultado identificado. | 0,49114 (v3) | Histórico. |
| J05 | v5: variantes EMA (`θ̄ ← dθ̄+(1−d)θ`). | 0,49081 | Histórico; menor público que v3, no ablación aislada de EMA. |
| J06 | v6: ventanas hasta `t−24`, conservando `t+1,t+2`. | 0,49396 | Histórico. |
| J07 | v7: U-Net128 con EMA; terreno extendido y SE (reponderación de canales aprendida) frente a v6; cinco bloques contiguos. | ND | Ejecutable; salidas no versionadas. |
| J08 | v8: maestro–alumno; peso pseudo 1 o 0,5 frente a alumno sin pseudo, con GFS del bloque evaluado. | ND | Validación transductiva; salidas no versionadas. |
| J09 | v9: 13 redes; añade cuatro U-Net con terreno extendido, dos con SE. | 0,49496 | Histórico; maestro de v10. |
| J10 | v10: añade tres alumnas U-Net con pseudoetiquetas del maestro y peso relativo de muestreo 0,5; promedio de 16 redes. | **0,49550** | Mejor público documentado. Incremento **+0,00054** vs v9; no valida causalidad. |

**Matemática e inputs.** U-Net residual: `GFS interpolado + sesgo medio(h,p) + corrección`; encoder de la grilla GFS completa, relieve, hora UTC. Incluye pendientes/orientación/elevación relativa y en v9 laplaciano, relieve a ~51 km y coordenadas. Las CNN predicen anomalías estandarizadas sobre climatología. AdamW/OneCycle; la U-Net usa `mean(MSE_j / escala_j²)` con pesos configurables, no el RMSE oficial exacto. En v10 todos los miembros usan GFS `t+1,t+2`; si falta un offset, se busca en su lado hacia `t` y se usa `t` como último recurso. Las alumnas no reciben WRF real del test según el código; sí se ajustan con predicciones sobre los mismos inputs de test.

**Validación local, no pública.** El notebook de entrega documenta 0,441 starter, 0,451 U-Net y 0,470 ensamble inicial en 16–30 junio; también 0,4782 vs 0,4683 en un contraste histórico v3/v2. No son v10 sobre C0–C2. v7 entrena sobre los otros cuatro bloques, incluidos posteriores. v8 usa GFS del bloque evaluado en el ajuste. La validación opcional del notebook construye ventanas antes de dividir, pudiendo cruzar el corte con GFS futuro. No se observó una tabla causal C0–C2 ni un control con todos los demás factores fijos para aislar el efecto de `t+1,t+2` o de las pseudoetiquetas.

**Reproducción documentada, no ejecutada en esta entrega.** Importar el notebook en Kaggle con los datos oficiales y ejecutar todas las celdas es la receta histórica de entrenamiento/CSV, **no** un comando de auditoría causal. `python app/ejemplo_producto.py` es el comando histórico del producto y consulta GFS operativo; no usarlo para validación competitiva. El checkpoint ~198 MB no se versionó; ver `models/README.md`. El notebook registra 49,2 min y diferencia máxima **0,005829** al recargar parámetros FP16; no prueba identidad del CSV, hash ni versión del entorno.

## Registro de investigaciones en curso

**Antes de empezar**, añadir una fila propia con fecha ISO (`AAAA-MM-DD`) y una hipótesis falsable. Las propuestas sin dueño **no son asignaciones**. Estados: **Por investigar**, **En investigación**, **Pendiente de implementación**, **En experimentación**, **Validado**, **Descartado**. No borrar resultados negativos: cambiar el estado y enlazar la evidencia. Plazo de investigación: **miércoles 2 de diciembre de 2026**.

| Responsable | Paper o técnica | Hipótesis | Estado | Fecha | Hallazgos |
|---|---|---|---|---|---|
| Sin asignar | P01: proceso generador WRF | Las condiciones iniciales/de frontera y el reprocesado permiten formular un límite de observabilidad comprobable. | Por investigar | — | El resumen del editor confirma dominios de 15 y 3 km; falta verificar continuidad y reinicios. |
| Sin asignar | Híbrido causal U-Net + R17 | Una U-Net sin GFS futuro ni pseudoetiquetas externas al prefijo tiene errores complementarios a R17. | Por investigar | — | Primero pedir predicciones comparables y congelar control. |
| Sin asignar | P14: DeepESD y transferencia | Una formulación probabilística o multi-modelo aporta una prueba distinta de R20, sin datos externos. | Por investigar | — | Referencia localizada; no hay implementación propia verificada. |
| Steve | R27: alineamiento, régimen orográfico latente y asimilación reducida | Separar capacidad de corrección con WRF de capacidad de inferencia causal desde GFS: deformación de B, mezcla física acotada con memoria térmica y actualización de un estado conjunto con innovación GFS. | Validado parcialmente; sin promoción | 2026-11-29 | H3 proyecta +0,106209 ideal, el filtro pierde; H1/H2 insuficientes. Sin nuevas semillas ni C3. |

## Índice de papers

**Implementado** indica que el expediente vincula la técnica al paper; no afirma réplica exacta. **Contextual** indica una referencia identificable, sin evidencia de que se usara para diseñar el experimento. **Pendiente** indica lectura o adopción por verificar. No contar referencias contextuales como trabajos realizados.

| Paper | DOI/enlace | Técnica | Responsable | Estado | Resultado asociado |
|---|---|---|---|---|---|
| P01 · Carhuancho et al., *Generating high-resolution climate data in the Andes using artificial intelligence* | [10.1016/j.aiig.2025.100143](https://doi.org/10.1016/j.aiig.2025.100143) | Generación WRF y downscaling | Steve | Revisado parcialmente; texto completo pendiente | R19, auditoría del proceso. |
| P02 · Proctor, Brunton y Kutz, *Dynamic Mode Decomposition with Control* | [10.1137/15M1013857](https://doi.org/10.1137/15M1013857) | DMDc | Steve | Implementado como variante | R19. |
| P03 · Lopez-Paz et al., *Unifying Distillation and Privileged Information* | [arXiv:1511.03643](https://arxiv.org/abs/1511.03643) | Aprendizaje privilegiado | Steve | Referencia metodológica de la adaptación | R17; no réplica del algoritmo del paper. |
| P04 · Lo Gerfo et al., *Spectral Algorithms for Supervised Learning* | [10.1162/neco.2008.05-07-517](https://doi.org/10.1162/neco.2008.05-07-517) | Regularización espectral | Steve | Implementado como contraste | R18. |
| P05 · Blanchard y Krämer, *Kernel Partial Least Squares is Universally Consistent* | [PMLR v9](https://proceedings.mlr.press/v9/blanchard10a.html) | Kernel PLS/CG | Steve | Implementado como contraste proyectado | R18. |
| P06 · Ronneberger et al., *U-Net* | [arXiv:1505.04597](https://arxiv.org/abs/1505.04597) | Encoder–decoder con saltos | Sin atribución | Contextual | R1, J01–J10. |
| P07 · Liu et al., *Swin Transformer* | [arXiv:2103.14030](https://arxiv.org/abs/2103.14030) | Atención por ventanas | Sin atribución | Contextual | R1, variante pequeña. |
| P08 · Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations* | [arXiv:2010.08895](https://arxiv.org/abs/2010.08895) | Operador Fourier | Sin atribución | Contextual | R7, rama de rango bajo. |
| P09 · Aitken, *On Least Squares and Linear Combination of Observations* | [10.1017/S0370164600014346](https://doi.org/10.1017/S0370164600014346) | GLS | Sin atribución | Contextual | R13a. |
| P10 · Álvarez, Rosasco y Lawrence, *Kernels for Vector-Valued Functions: A Review* | [arXiv:1106.6251](https://arxiv.org/abs/1106.6251) | Kernels multisalida | Sin atribución | Contextual | R13b. |
| P11 · Kolda y Bader, *Tensor Decompositions and Applications* | [10.1137/07070111X](https://doi.org/10.1137/07070111X) | CP/tensores | Sin atribución | Contextual | R13c. |
| P12 · Jacobs et al., *Adaptive Mixtures of Local Experts* | [10.1162/neco.1991.3.1.79](https://doi.org/10.1162/neco.1991.3.1.79) | Mixture of Experts | Sin atribución | Contextual | R17b. |
| P13 · Shi et al., *Convolutional LSTM Network* | [arXiv:1506.04214](https://arxiv.org/abs/1506.04214) | ConvLSTM | Sin asignar | Pendiente | Sin resultado propio verificado. |
| P14 · Baño-Medina et al., *Downscaling multi-model climate projection ensembles with deep learning (DeepESD)* | [10.5194/gmd-15-6747-2022](https://doi.org/10.5194/gmd-15-6747-2022) | Downscaling estadístico CNN | Sin asignar | Pendiente | Sin resultado propio verificado. |
| P15 · Hu, Shen y Sun, *Squeeze-and-Excitation Networks* | [arXiv:1709.01507](https://arxiv.org/abs/1709.01507) | Reponderación de canales | Sin atribución | Contextual | J07/J09. |
| P16 · Hinton, Vinyals y Dean, *Distilling the Knowledge in a Neural Network* | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) | Maestro–alumno | Sin atribución | Contextual | J08/J10, pseudoetiquetado no equivalente. |
| — | Sin referencia primaria enlazada en los notebooks de Jean | EMA y receta específica de pseudoetiquetado | Por confirmar con Jean | Referencia no verificada | No atribuir a un paper sin evidencia. |

## Obstáculos y próximas decisiones

- **Memoria y huecos.** R19 encontró 12 huecos, 257 horas ausentes, tres de 24/96/121 h. No se pueden llamar reinicios WRF sin evidencia. El estado WRF observado redujo el SSE modal **58,6 % a 1 h**, **24,2 % a 3 h**, **4,4 % a 6 h** en oráculo; la historia GFS aportó **≈0,8–1,5 %** frente a GFS instantáneo. No ampliar DMDc/GRU con las mismas entradas sin un mecanismo nuevo.
- **Detalle y transferencia.** Los errores finos son concentrados y su dirección difícil de corregir; mejorar capacidad, cantidad de píxeles o similitud topográfica no bastó. C0 sigue siendo el corte más débil. No equiparar falta de mejora a un límite irreducible.
- **Integración.** Solicitar a Jean predicciones causales por corte y manifiestos. Si no existen, considerar más adelante una única U-Net residual causal frente a un control de misma arquitectura y entradas, y probar mezcla fija al 50 % con R17. Separar el beneficio de arquitectura, contexto bidireccional y transducción; no promover por score público ni proxy aislado.
- **Aclarar antes de experimentar:** disponibilidad de GFS `t+1,t+2` al emitir un pronóstico (misma corrida e instante de emisión o no), reglas de la competencia para pseudoetiquetado, y propósito operativo frente a reconstrucción retrospectiva. Pedir a Jean referencias utilizadas, salidas v7/v8, manifiesto verificable del checkpoint y, si es posible, validación C0–C2 pareada. No descargar pesos durante esta fase de documentación.
- **Reproducibilidad pendiente:** prefijos anteriores completos de R4/R7, replay CSV exacto de R8 P2, regularización conjunta R18, y posible evidencia externa al entorno de R21, ConvLSTM y DeepESD. TabPFN no se evaluó por falta de autorización verificable para el checkpoint. Ningún pendiente implica autorización para entrenar.
