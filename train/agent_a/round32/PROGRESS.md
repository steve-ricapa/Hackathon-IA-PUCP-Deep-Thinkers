# R32 · seguimiento

Inicio registrado: 2026-11-30 03:41:41 −05; horizonte solicitado 10:41:41; no iniciar trabajos largos después de 10:11:41. Rama sincronizada inicialmente en `c0e2208`. No hay ejecución desatendida fuera del mecanismo existente.

## Primera iteración: decisiones previas

- A01/A02/A03/A05/A06: sobre marzo–abril, tres ambientes previos de igual tamaño en soporte UTC cada 3 h; emparejamiento posterior→previo por hora y PC de GFS con escalado común ajustado en el primer ambiente. Comparar sesgo cuadrático y dispersión dentro de pares, con y sin caliper fijado dentro del primer ambiente. Informar cobertura y métricas por bloque; no interpretar contrastes como varianza irreducible ni causas físicas. Ángulos principales de subespacios de covarianza cruzada en una base común. Descomposición del deterioro mediante estratos soporte fijados en prefijo; componentes por falta de soporte no identificados se mantienen separados.
- B01/B02/B04/B08: ridge con interacciones continuas y contracción comparado con el mismo diseño aditivo y coeficientes fijos. Fecha acotada al rango centrado del prefijo, elevación solar geométrica y amplitud diurna; ninguna es una medición radiativa. Comparar predicción directa y mezcla fija 25 % con R28, sin ajuste de pesos. Transformaciones por prefijo; P0 para diagnóstico, E0/E1 para puerta. OOF E0→E1 sería experimento separado, no reciclaje de residuos in-sample.
- C01/C03/C08/H03: comparar filtros elípticos geométricos y de terreno, bases de gradiente/rotación truncadas frente a DCT/EOF, sombra explícita frente a elevación solar sin oclusión, y bases espectrales adaptadas vs DCT. Un filtro lineal e isotrópico puede absorberse en una regresión espacial libre: el brazo físico debe limitar capacidad o variar por estado. No inferir presión, flujo vertical ni radiación.
- D07/D15/F06 y otras familias: métrica derivada de gradientes RBF con control KRR exacto, ruido estructurado de entradas como sensibilidad (no error verdadero observado), e inverso WRF→GFS para consistencia débil. `F06` es el inverso; F07 se trata como el mismo ciclo débil y no como segundo hallazgo.
- Puerta inicial: exigir mejora del control pareado y de R28 en E0/E1, positiva en ambos cortes y al menos 3/4 semanas; no escalar señales menores de +0,002 en la mezcla sin nueva justificación. Congelar protocolo y selección antes de cualquier comparación C0–C2. C3 permanece cerrado. Agregar SSE por hora/píxel, no promediar scores. Registrar ventanas UTC 24/72/168 h y peor exclusión semanal.

## Reproducción R28

`git log --all --` para R8, `round26/r3.py`, `starter.py`, `training.py` sin resultados en las refs locales sincronizadas examinadas. No importar archivos locales sin procedencia ni copiar cachés como sustituto de ajuste.

## Segunda tanda, fijada antes de correr

- D07: RFM RBF con una actualización de métrica `M ← 0,5 I + 0,5 d G/tr(G)`, donde `G` promedia productos de gradientes de cuatro PCs U/V en puntos de entrenamiento. Control RBF KRR idéntico con `M=I`. D15/I11: penalizar sensibilidad a direcciones de variación horaria corta de GFS, estimadas en prefijo, contra ridge con la misma traza de penalización. Es una prueba de robustez, no identificación de ruido observado.
- F06: inverso ridge de modos WRF a GFS, penalización débil de inconsistencia sobre esos mismos modos. Resolver la ecuación de Sylvester con interceptos centrados. Comparador: mismo ridge con peso de ciclo cero. F07 no se cuenta aparte.
- E01/I02/J01: branch/trunk coordenado para 4 modos U/V, contra decoder libre de rango y parámetros aproximadamente pareados. Group DRO sobre cuartiles de velocidad GFS en el prefijo con mitad de masa uniforme, contra ERM. MDN de dos gaussianas diagonales en cuatro EOF comparada contra la misma cabeza y media de mezcla entrenada por MSE; se evalúa solo la media. CPU, semilla 32, 24 épocas fijas, sin selección de épocas.
- K11: anclar KRR al extrapolador ridge según distancia al vecino del mismo UTC, calibrada solo con pares intraprefijo separados por al menos 24 h. Comparar con KRR, ridge y su mezcla fija. Es una hipótesis sobre soporte de GFS, no una puerta aprendida con errores WRF.
- C03/H08: subespacio vectorial truncado que incluye gradientes y sus rotaciones, más dos traslaciones uniformes, sin suponer divergencia nula o frontera periódica. Es una base tipo Hodge, no una descomposición exacta ni condiciones de frontera WRF observadas. Comparar igual rango con base escalar por canal y EOF vectorial.

## Resultados de la primera iteración (hasta las 03:50 −05)

- A01/A02/A05/A06, 79 horas por ambiente (prefijo de P0/P0/E0/E1). Transferir E0→E1 da **0,467129** frente a P0→E1 **0,430598** y prefijo→E1 **0,424452**, con misma base/clima y n. No es un sustituto para R28 (soporte reducido). Cobertura **97–100 %** con caliper 1,705, que resulta poco discriminativo. Entre P0 y E1, la diferencia emparejada del residual medio regional de RH fue **−2,20 pp**, frente a **−0,21 pp** entre P0 y E0; donantes se pueden repetir. La covarianza cruzada tiene direcciones inestables (ángulos principales P0/E1 **25–84°**), pero no se separa variación muestral de cambio real de operador.
- A03: con donante P0 fijo, E0→E1 incrementa MSE normalizada de RH **0,03866**: **0,00039** por mezcla de estratos de hora/soporte y **0,03828** dentro de ellos. Estratos gruesos y caliper permisivo: no identifica sesgo, varianza o causa física. El contraste con fuente anterior no conserva el signo para RH.
- B: mejor interacción, solar **0,548142** contra aditiva **0,547973**; tendencia y amplitud diurna pierden contra sus controles. KRR32 **0,548459**. R28 común **0,549517** (191 h); se mantiene sin promover.
- C/H: elíptico de terreno **0,547077** vs uniforme **0,547131**; sombra explícita **0,543237** vs solar sin sombra **0,543233**; Laplaciano de terreno **0,547337** vs uniforme **0,547252**. Hodge truncado **0,547010** vs escalar **0,547225** y EOF **0,547827**. Elliptic usa resolvente geométrico fijo, no cierre atmosférico aprendido; la calibración local sí se ajusta. H03 usa base espectral uniforme, no DCT exacto.
- D/F: RFM de cuatro PCs **+0,000560** directo vs KRR pero **−0,000008** en mezcla. Contracción por cambios horarios y ciclo inverso no mejoran la mezcla a la precisión relevante.
- E/I/J: trunk **0,547227** vs decoder libre **0,547291**; Group DRO **0,546966** vs ERM **0,547291**; MDN **0,547316** vs misma media con MSE **0,547222**. No superar R28 no descarta operadores más expresivos. El primer intento neural falló por tipo de índices del grupo; corregido y repetido.
- K11: mejor mezcla nueva **0,548476**, **−0,001041** vs R28, cerca de KRR **0,548459**; directo pierde frente a mezcla constante de ridge/KRR. Sin escala por esta señal. Ningún candidato nuevo puntuado en C0–C2.

## Tercera tanda: geometría de mensajes y sensibilidad temporal

- E05: usar 4 nodos GFS que encierran cada celda gruesa WRF (9 km); comparar mezcla bilineal de encodings contra redistribución acotada de las cuatro masas bilineales, condicionada por relieve, desplazamiento y estado local. Mismos mensajes, cabeza y muestras; control usa logits solo como factor común que se cancela. Agregar compensación local sobre climatología y GFS, cuatro variables, mezcla 25 % fija. Es un grafo reducido, no GNOT ni U-Net.
- A02 sensibilidad X01: comparar pares recíprocos, caliper mediano y comparación dentro del mismo ambiente con igual separación mínima. Resumir tamaños efectivos por donante y semanas; si el contraste desaparece con soporte estricto, no concluir cambio condicional robusto. Diagnóstico no altera la puerta predictiva.
- F15: aprender un centro de contracción ridge usando únicamente errores de episodios forward internos. Comparar contra centro cero y contra un centro aprendido por ERM en los mismos bloques fuente; para los tres, la adaptación final usa el mismo prefijo completo. Representación fijada en el primer tercio del prefijo, purge de 24 horas, cuatro modos de salida. No adaptación con WRF de evaluación.

### Resultados de la tercera tanda

- X01: caliper más estricto **0,845** retiene **20/79** pares P0→E1 (14,3 donantes efectivos por multiplicidad); diferencia media RH **−1,66 pp**. Con reciprocidad, quedan **13** y **−1,63 pp**. Pero E0→E0 da **−1,58 pp** con reciprocidad y E0→E1 **−0,65 pp**. La diferencia de P0→E1 resiste el caliper, no distingue variación intra-ambiente de una ruptura entre ambientes. Los donantes efectivos no son episodios independientes.
- E05: grafo aprendido/directo **0,502194** vs pesos fijos **0,501817**; mezclas **0,546897** vs **0,546878**. El incremento de atención es menor de +0,002 incluso frente al control de arquitectura. RMSE mezcla **7,1662 / 0,7862 / 1,4457 / 1,2719**, 191 h; no escala.
- F15: centro meta **0,546113** en mezcla vs centro cero **0,546406**, centro ERM **0,546395**. La versión pequeña y su representación temprana no muestran señal para ampliar.

### Reproducción local

Con las fuentes y cachés del workspace histórico. Los módulos escriben arrays de SSE y diagnósticos solo en `.private/experiments/round32`; `report` genera agregados publicables. No se puede ejecutar el linaje R28 desde un clon limpio de esta rama.

```powershell
$env:OPENBLAS_NUM_THREADS='2'
$run='import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module(sys.argv.pop(1),run_name="__main__")'
foreach ($m in 'shift','seasonal','terrain','stats','neural','hybrid','graph','matched','meta','report') {
  .\.venv\Scripts\python.exe -B -u -c $run "train.agent_a.round32.$m"
}
.\.venv\Scripts\python.exe -B -c $run unittest -q train.agent_a.round32.test_round32
```

`RESULTS.csv` es generado y queda local: la regla del repositorio ignora CSV; no se forzó su publicación. Los agregados del piloto también se conservan en la cola versionada.

### Punto de control de continuidad

A las 03:57:30 −05 habían pasado **15 min 49 s**, quedaban **404 min 11 s** del horizonte solicitado. Cola: **142 IDs**, con **17** entradas de pilotos rechazados, **6** diagnósticos verificados en su alcance, **11** bloqueos, **2** duplicados y **106** pendientes. Esto no constituye agotamiento de la cola ni cierre. Nueva prueba de clon limpio del commit `243b107`: falla antes de abrir datos con `ModuleNotFoundError: No module named 'train.agent_a.round8'`. El remoto autorizado solo anuncia `main` y `pruebas_steve`; ninguna referencia adicional localizada contiene el módulo. Pasaron **22** pruebas dirigidas (R32/R31/R28). Mitra: smoke solo del wheel Torch aislado, no del modelo.

### Tanda RH (B07/B09)

La señal científica más clara fue cambio descriptivo de RH. Probar corrección RH/T solo en E1, estimada sobre residuo OOF E0 purgado 24 h. Contrastar media constante, hora solar aditiva, y estado presente/contraste causal de 24 h. El bloque temprano E0 no tiene OOF R28 anterior y no puntúa aquí. Contracción y mezcla 25 % fijas; ni presión ni humedad específica. Un candidato de este único corte no cumple la puerta E0/E1 por sí solo.

`humidity`: E1, R28 **0,553176**, media **0,552538**, solar **0,552594**, estado actual **0,552644**, estado más contraste 24 h **0,552704**. Condicionar el ajuste reduce el daño frente a sumar una media OOF, pero no recupera la oportunidad de RH respecto a dejar R28 intacto. Reproducir con el mismo `$run` y `train.agent_a.round32.humidity` antes de `report`.

### Tanda transporte (C02/C11)

Comparar forzamientos T y RH/e arrastrados desde GFS de hace 1 h por paso semi-lagrangiano de viento presente, recortado al dominio, con la misma historia sin desplazamiento. Mezclar con anclaje contemporáneo y calibrar la corrección local con ridge común. Comparar el mismo transporte en RH/T frente a presión parcial de vapor/T; no se modelan fuentes de vapor ni la presión total. Falta causal anterior: usar el campo presente, ya disponible. Validar E0/E1, mezcla 25 % contra R28.

`transport`: E0/E1 RH arrastrado **0,548969** vs anclaje **0,548982**; vapor arrastrado **0,549062** vs anclaje **0,549087**. El vapor fue mejor que RH en este ajuste, pero la advección empeoró ambos controles y ninguna mezcla supera **0,549517**. No se incluyó difusión explícita ni se falsó todo modelo de transporte. En reproducción correr `humidity` y `transport` antes de `report`.

### Tanda estadística no estacionaria (D04/D13/H06)

- D04: kernel Gibbs PSD con largo isotrópico por fila dependiente de un escalar (velocidad media GFS, cuartiles del prefijo). Comparar `ℓ=1` con `ℓ=0,75/1,25`, misma regularización. Es un predictor de media tipo GP con ruido fijo, no posterior calibrado.
- D13: hojas de árbol somero supervisado con regresión lineal contraída hacia el modelo global, comparadas con ridge global y árbol de hojas constantes en igual espacio. Sin optimizar profundidad.
- H06: diccionario de ocho patrones U/V con activaciones L1 y ridge en códigos, contra EOF8+ridge con idénticos inputs. Las activaciones de evaluación se predicen, no se ajustan con WRF de evaluación.

`nonstationary`: en E0/E1, Gibbs **0,548215** vs KRR8 **0,548065**; hoja lineal **0,547979** vs ridge8 **0,547815** y árbol de hoja constante **0,547125**; diccionario **0,547834** vs EOF8 **0,547815**. Las tres ganancias pareadas son inferiores a +0,002 y ninguna mezcla alcanza R28. Ejecutar `nonstationary` antes de `report`.

A las 04:02:05 −05: **20 min 24 s** transcurridos, **399 min 36 s** del horizonte solicitado. Cola: 24 IDs predictivos rechazados, 6 diagnósticos verificados en su alcance, 11 bloqueos, 2 duplicados y 99 pendientes. **24 pruebas** dirigidas pasaron. La mejor mezcla nueva del panel común es el control de anclaje vapor/T **0,549087** (−0,000430); el brazo físico **0,549062** (−0,000455). No comparable directamente con el score histórico de C0–C2.

### C07: accesibilidad geodésica

Usar grafo de 8 vecinos del DEM agregado a 9 km, coste de arco `d × (1 + |Δz|/500m)` y peso de influencia `exp(−distancia/18km)`, normalizado por destino. Comparar exactamente el mismo operador sin penalizar desnivel y sin alisamiento. GFS alineado es el forzamiento; no inventar DEM fuera del dominio WRF. No equivale al resolvente C01: la distribución se construye con caminos mínimos, no con difusión. Probar predicción residual local de U/V con la misma capacidad; solo escala si la contribución geométrica gana al control y a R28.

`geodesic`: terreno **0,548193**, crudo **0,548144**, plano **0,548126**, R28 **0,549517**. +0,000049 contra el mejor control local; no escala. Ejecutar `geodesic` antes de `report`.

### Próximos experimentos no ejecutados

La cola no está agotada. Priorizar C06 (conectividad entre valles, no otra distancia de coste mínimo), F01 (predecir embeddings, sin reconstrucción de entradas), I04 (interferencia de gradientes entre canales) y G07 (solo tras acreditar una ruta oficial CUDA reproducible y resolver elegibilidad). No rehacer los contrastes negativos con solo otro hiperparámetro. Los demás IDs `PENDING` no se consideran auditados ni descartados.

### E14: trayectoria controlada con huecos

Para cada hora, tomar hasta ocho observaciones GFS disponibles, incluyendo presente, PCA16 ajustada por prefijo, y tiempo UTC transcurrido. Contrastar una transición discreta `Δs=f(s, Δp, Δh)` contra integración Euler de `ds/dt=f(s, Δp/Δh, Δh)` en dos subpasos; mismos parámetros e información. Las horas faltantes no se interpolan con datos posteriores a la consulta; la trayectoria lineal entre observaciones ya conocidas no certifica el estado meteorológico entre ellas. Tiempo acotado a 12 h como descriptor efectivo. Objetivo: 4 PCs de error grueso U/V respecto a offset. Semilla 32, 15 épocas, E0/E1 y mezcla fija 25 %.

`controlled`: continuo **0,547550** vs discreto **0,547645** (directo **0,488512** vs **0,489461**). No se justifica escalar esta discretización. Ejecutar `controlled` antes de `report`.

### Mejores mezclas y comparación pareada

| Diseño E0/E1 | Score | ΔR28 |
|---|---:|---:|
| Vapor/T, anclaje sin transporte (control nuevo) | 0,549087 | −0,000430 |
| C11 vapor/T, transporte | 0,549062 | −0,000455 |
| RH/T sin transporte (control nuevo) | 0,548982 | −0,000535 |
| C02 RH/T, transporte | 0,548969 | −0,000548 |
| K11 soporte | 0,548476 | −0,001041 |

El anclaje vapor/T gana 12/24 ventanas 24 h, 4/9 de 72 h y 2/4 semanas. RMSE **7,15254 / 0,78626 / 1,43329 / 1,26425**. El transporte vapor/T gana 11/24, 4/9 y 1/4; RMSE **7,14872 / 0,78678 / 1,43329 / 1,26425**. Los minutos orientativos no son el tiempo de ajuste; la columna `seconds` en la cola indica el tiempo de la tanda del candidato o del ajuste cuando está instrumentado. No se suman renglones que comparten tanda.

### I04: conflictos de gradiente entre variables

Comparar ERM y PCGrad en la misma MLP de cuatro cabezas; 4 PCs por canal ajustadas en prefijo y residual grueso a 9 km. El promedio y la cirugía calculan los mismos cuatro gradientes de tronco por lote; modificar solo el tronco compartido. Medir frecuencia de producto escalar negativo. Los pesos de la pérdida quedan iguales; no es otro ajuste de pesos de canales. Semilla 32 y 16 épocas, E0/E1.

`gradient`: conflicto en **33,9/31,3 %** de pares ordenados de canales durante ajuste PCGrad en E0/E1; mezclas **0,544606** PCGrad y **0,544605** ERM. El conflicto de gradientes no implicó una mejora del score al proyectarlos. Ejecutar `gradient` antes de `report`.

### F01: representación predictiva lineal (precursor de JEPA)

Usar pares de GFS separados +3 h exclusivamente dentro del prefijo. Seleccionar direcciones de entrada predictivas de embeddings PC de GFS posterior, por SVD de covarianza cruzada de PC blanqueadas y contracción regularizada. Predecir WRF desde la proyección de GFS causal a 8 dimensiones; contrastar contra las primeras 8 PCs y una permutación por día del objetivo auxiliar que conserve fase diurna aproximada. No llamar JEPA neuronal al piloto lineal. El GFS posterior del bloque de evaluación es inaccesible como predictor.

`predictive`: proyección predictiva **0,547545** vs PCA **0,547756** y permutación a igual hora UTC **0,546953**. El objetivo genuino supera su control permutado, no PCA ordinaria ni R28. La implementación usa escalado PC y truncamiento SVD, no regularizador adicional ni JEPA neuronal.

### Reproducción de la tanda completa

Con la misma definición PowerShell de `$run` de arriba (reemplaza la lista anterior):

```powershell
foreach ($m in 'shift','seasonal','terrain','stats','neural','hybrid','graph','matched','meta','humidity','transport','nonstationary','geodesic','controlled','gradient','predictive','report') {
  .\.venv\Scripts\python.exe -B -u -c $run "train.agent_a.round32.$m"
}
```

### Estado de esta entrega

A las 04:08:33 −05: **26 min 52 s** transcurridos, **393 min 08 s** restantes del horizonte pedido. Se registran **142 IDs**: **28** contrastes predictivos rechazados en sus diseños concretos, **6** diagnósticos verificados, **11** bloqueos, **2** duplicados y **95** pendientes. **26 pruebas** dirigidas pasaron. Ningún entrenamiento queda corriendo. Es una entrega parcial: no se agotó el presupuesto ni la cola, no se alcanzó 0,60 y no se certificó R28 autónomo. No se puntuaron candidatos en C0–C2 ni se abrieron C3, test o leaderboard. Git solo en `deep-thinkers/pruebas_steve`.

## Reanudación desde `034dca0`: bloque 1

Preflight 04:14:17 −05, 6 h 27 min 24 s hasta el horizonte de pared original; se conserva el corte de trabajos largos 10:11:41. Sin repetir brazos terminados. E0/E1, purga 24 h, CPU, mezcla fija 25 %, mismos píxeles y puerta original. G0/G1: diseños nuevos con solapamientos acotados, solo DEM/GFS actuales o causales y WRF del prefijo para ajustar; ningún peso externo.

| ID | Mecanismo y control fijados antes del smoke |
|---|---|
| B03 | Pendiente temporal de la respuesta local T/RH multiplicada por relieve relativo a 9 km, frente a la misma pendiente uniforme. Ambos controlan clima horario y las mismas entradas actuales; a diferencia de B01/B02, se comparte espacialmente la modificación de sensibilidad al relieve, no se deja libre por modo. |
| B06 | Dos operadores de medio prefijo con desviaciones contraídas hacia el global; inferir con centro más la mitad del contraste reciente–antiguo. Control global con iguales entradas y shrinkage. R31 comparó subconjuntos de historia, no extrapolación de la respuesta con partial pooling. |
| C04 | Ridge vectorial con pérdida de divergencia/vorticidad reconstruidas sobre grilla 9 km, sin truncar Hodge. Frente a ridge de igual penalización de coeficientes. Pérdida auxiliar por sí sola se cancela en OLS no restringido; con ridge cambia la contracción según modo. |
| C06 | Cuencas de descenso discreto DEM; elegir cuenca vecina por mínimo collado relativo a ambos fondos. Usar la diferencia de forzamiento GFS respecto al vecino como una vista regional. Control con vecino por centroides dentro de las mismas fronteras y control ancla. No es C07 (no modifica una métrica de caminos mínimos). |
| D05 | Suma de un kernel lineal con independencia U/V y un RBF con matriz de coregionalización estimada en prefijo. Control misma suma con identidad. R13b es separable; esta suma no lo es cuando se estiman autovalores distintos. Es un predictor de media, no cobertura calibrada. |

Smoke antes de datos: probar capacidad de distinguir campos vectoriales, conectividad de dos cuencas sintéticas, independencia de lotes y reducción del modelo acoplado al control bajo identidad. Falsación predictiva: sin incremento frente al control pareado y R28, no promover; sin estabilidad de cortes y semanas, no concluir transferibilidad.

Resultados 04:25:21–04:25:33: B03 **0,548836** vs **0,548846**; B06 **0,547479** vs **0,547974**; C04 **0,547957** vs **0,547974**; C06 **0,548275** vs **0,548224** (ancla **0,548144**, 25 cuencas discretas); D05 **0,548314** vs **0,548311**. Ninguno supera R28 **0,549517** ni gana más de una semana. El primer smoke se detuvo antes de datos por redondeo de 5,55e−17; quedó corregida la tolerancia absoluta. B03 modula la contracción de la interacción por relieve, no mide una sensibilidad física. Comando: `& .\.venv\Scripts\python.exe -B -u -c $run train.agent_a.round32.continuation`; luego `report` para agregados. Quedan **90 pendientes**.

## Reanudación: bloque 2

Mismos gates y panel. G0/G1: no repetir trunk U/V estático, grafo bipartito ni kernel multivista local R10; sin pesos ni datos externos. Cinco contrastes:

- E02: branch compartido entre cuatro variables frente a cuatro branches separados, con total de pesos aproximadamente pareado y mismos cuatro trunks por canal. Esto cambia la transferencia entre variables, no solo las dimensiones de E01.
- E03: dos bancos de coordenadas por variable; un gate pequeño condicionado por GFS mezcla bases, contra capacidad equivalente con gate fijo. No es un promedio de modelos R17b: el gate actúa sobre funciones del mismo trunk. Objetivo grueso a 9 km; seis modos efectivos como máximo (tres por banco), semilla 32 y 18 épocas.
- E06: mensaje regional 18 km por promedio y prolongación comparado con mensaje 9 km local, misma cabeza y ancho. Vecindad agregada después de alinear GFS; no se reestima la atención GFS→WRF de E05.
- D08: sparse group lasso en proyecciones PCA separadas por RH/T/U/V GFS, frente a ridge con los mismos grupos y a lasso sin término grupal. Dos penalizaciones fijas en unidades de gradiente inicial; objetivo U/V a 9 km.
- D12: sumas de RBF sobre cada campo completo causal, sin kernels locales, vs RBF conjunto; mismo rango de salida, escalas y regularización. R10 mezcla vistas regionales, no impone aditividad separada por variable en la función de campo completo.

Smoke: contrato de formas, ausencia de interacción por lote, conservación de un campo constante en la agregación regional y verificación numérica del proximal por casos límite. Los candidatos sólo escalan con ventaja pareada y temporalmente estable, no por reducción de pérdida interna.

Resultados 04:27:43–04:28:20: E02 **0,543926** vs **0,544930**; E03 **0,543979** vs **0,543926**; E06 **0,546990** vs **0,546862**; D08 **0,547562** vs **0,547531** (ridge **0,547567**); D12 **0,547430** vs **0,547968**. Ninguno supera R28 ni gana más de una semana. E06 prueba un mensaje de contexto agregado, no atención multiescala completa; E03 modula la combinación de dos bancos, no permite deformar cada base libremente. Quedaron **85 pendientes**. Ejecutar `continuation2` con `$run` y luego `report`.

## Reanudación: bloque 3

G0/G1: cinco diseños distintos, sin reutilizar un brazo descartado como candidato. Mismos cortes, purga, puerta, DEM/GFS oficiales. CPU.

- B11: GP de coeficientes con kernel `Klin·Ktemp` (pendientes dependientes de temperatura GFS actual) frente a `Ktemp` aditivo y a `Klin` de igual escala. La covarianza de pendientes, no la distancia conjunta de Gibbs, cambia la función. Solo media predictiva, sin afirmar incertidumbre calibrada.
- C09: factor geométrico de cielo `mean_az cos²(horizonte)`; interacción de cielo y noche con anomalías RH/T contemporáneas, frente a interacción con relieve relativo. Ventana y direcciones fijas de C08 pero aquí cuenta el hemisferio y no la oclusión en la dirección solar.
- H01: elementos bilineales rectangulares, 9×5 nodos; concentrar nudos según marginales de rugosidad DEM, o espaciar uniformemente a dimensión igual. Proyectar el residual WRF de entrenamiento, inferir sus coeficientes por ridge. No son eigenfunciones de Laplaciano ni interpolación de WRF observado en inferencia.
- K12: proyectar U/V en direcciones de entrada estimadas por covarianza cruzada con los objetivos U/V que son comunes a las dos mitades cronológicas. Usar la media armónica de dos matrices PSD con piso fijo, frente a selección por covarianza agrupada a igual rango y ridge. A06 solo diagnosticaba ángulos; F01 predecía GFS posterior.
- D03: precursor MARS univariado por dirección, selección forward de bisagras en cuantiles por reducción del gradiente residual, con ridge de conjunto y extrapolación acotada. Control mismos términos y grado sin selección supervisada. Sin interacción ni poda completa; no se interpreta como benchmark de MARS completo.

Resultados 04:29:44–04:29:55: B11 **0,547860** vs **0,548002**; C09 **0,548829** vs **0,548832**; H01 **0,547523** vs **0,547484**; K12 **0,547383** vs **0,548055**; D03 **0,547896** vs **0,547911**. Ninguno supera R28 ni gana más de una semana. C09 conserva magnitud en la interacción: normalizar esa columna por separado habría cancelado casi toda la diferencia entre máscara de cielo y relieve. Ejecutar `continuation3` con `$run` y luego `report`. Quedan **80 pendientes** al final del bloque.

## Reanudación: bloque 4

E0/E1, purga 24 h, CPU y puerta sin cambios. G0/G1: solo fuentes oficiales, sin repetir transporte semilagrangiano ni filtros espaciales estáticos.

- C10: ajustar la respuesta T a un estado GFS causal de relajación de anomalías a 9 km. Comparar transición difusiva acoplada entre celdas contra relajación local idéntica sin flujo espacial. No son conductancias físicas observadas. En huecos no hay reconstrucción: reiniciar con GFS presente.
- K08: temperatura dinámica C10 fija; presión parcial de vapor estimada con una cabeza estadística con/sin estado térmico retardado. Comparar mismos cuatro predictores, reemplazando ese predictor por T presente. Evaluar media RH reconstruida, no humedad específica.
- F08: penalizar errores de contraste de viento entre extremos de elevación de una misma franja, no derivadas de vecinos C04. Control con pares de igual tamaño elegidos por coordenada sin relieve y ridge sin contraste. La pérdida combinada altera contracción en modos definidos por el DEM; no usar regiones elegidas por error.
- D09: evidencia marginal de un modelo bayesiano lineal con cuatro varianzas agrupadas por variable GFS frente a una varianza compartida estimada por la misma regla EM. Comparar además ridge. No es el proximal de D08 ni inferencia de importancia causal.
- I08: imponer curvatura direccional de una cabeza de bisagras en el borde del soporte por diferencias finitas simétricas sobre el prefijo. Control penalización con la misma traza sobre las bisagras, no otra elección de regularización posterior. No confundir con penalizar variaciones de primer orden D15.

Smoke: invariancia de prefijo y reinicio de estado, preservación de constantes, positividad de varianzas y estabilidad de lotes. Si no supera la puerta temprana, descartar el diseño concreto y seguir.

C10 **0,549508168** vs **0,549504810** (R28 **0,549516598**); K08 **0,549298** vs **0,549300**; F08 **0,547639** vs **0,547629**; D09 **0,547589** vs **0,547567**; I08 **0,546937** vs **0,546821**. El acoplamiento térmico aporta +0,00000336 vs relajación local, no frente a R28. El casi empate no amerita ampliar ni implica identidad física. Ejecutar `continuation4` con `$run` y luego `report`; quedan **75 pendientes**.

## Reanudación: bloque 5

G0/G1: CPU y soporte común E0/E1, purga 24 h; no repetir JEPA lineal ni MDN. Cabeza común sobre 4 EOF por canal + entrada PCA32. Semilla 32, 24 épocas sin elección por score.

- F02: VICReg auxiliar entre dos vistas con máscaras aleatorias de PCs del mismo ejemplo GFS causal; no implantar invariancia entre horas distintas. Control con ambas vistas y misma pérdida supervisada, sin términos de similitud/varianza/covarianza.
- F10: ocultación estructurada de un canal de etiquetas por ejemplo y penalización pequeña de dispersión de medias en subconjuntos solo mediante la máscara de pérdida (sin usar etiquetas como entradas). Contrastar frente a la misma cabeza con los cuatro canales observados. Es regularización por máscara de gradientes, no una fuente nueva de observaciones.
- I09: SAM con radio 0,03 vs actualización ordinaria con dos evaluaciones de gradiente por lote. Sin búsquedas de radio.
- I10: promedio de pesos de las últimas ocho épocas frente a EMA de esas épocas (decaimiento 0,8) y última iteración; mismo entrenamiento, no ensamble de predicciones.
- J05: cVAE con posterior auxiliar entrenado con WRF histórico y prior diagonal aprendido desde GFS; inferencia media con 32 muestras antitéticas fijas. Control misma cabeza no lineal con latente cero; no usar posterior de evaluación. Contrasta contra regresión determinista, no contra el oráculo de mejor muestra.

F02 **0,545445** vs **0,545528**; F10 **0,544844** vs **0,544682**; I09 **0,544790** vs **0,544682**; I10 **0,544926** vs EMA **0,544932**; J05 **0,545572** vs **0,544682** (Δ pareado +0,000890). Ninguno pasa la puerta. F02 usa vistas causales de la misma hora, no prueba invariancia temporal; J05 solo puntúa la media aproximada y no calibra las muestras. Ejecutar `continuation5` con `$run` y luego `report`; quedan **70 pendientes**.

## Reanudación: bloque 6, diagnósticos sin selección

G0/G1: P0/E0/E1 únicamente; las etiquetas posteriores al ajuste se usan para métricas y descripciones, nunca para inferencia. No repetir A01/A02/A03/A05/A06/X01. Estos cinco contrastes no nominan candidatos.

- A04: clasificador logístico balanceado de dos mitades del prefijo que convierte odds en una razón de densidad proxy. Contrastar con predicción de clase constante y evaluar transferencia a la primera semana E0/E1 contra una semana histórica retenida; no reponderar ajustes ni recalibrar con el bloque de destino.
- A07: estratificar el score de cuatro etapas R28 verificadas (R3/R8/R10/R17) usando rango robusto de convexidad por coordenada PC del prefijo (no distancia a análogos de A05). Umbrales fijos por cuantiles, declarar tamaño e interpretar solo en la proyección.
- A08: pendiente transversal de T vs DEM, estimada en cada hora tras controlar T GFS alineada con coeficiente espacial común por hora. Medir transferencia de la pendiente climatológica por hora UTC vs una pendiente global, con estabilidad semanal; no identificar lapse rate vertical físico.
- A09: estratos prefijados de extremo por velocidad GFS y cambio horario RH GFS; umbral 90 % en prefijo y hoy frente a ayer inmediato exacto, sin seleccionar episodios por error. Contrastar fracción de error por hora frente a estratos no extremos de R28.
- A10: semivariograma de anomalías WRF regionales en soporte GFS próximo/lejos, pares a igual hora UTC estratificados por lag 24–72/96–168 h, cortes reportados separados. Fijar umbrales en prefijo y contabilizar donantes distintos; estimar sensibilidad semana omitida, no error irreducible.

Resultados 04:38:26–04:38:28. A04: AUC de destino **0,874/0,567** en E0/E1; Brier **0,479/0,700** vs **0,250** constante a 0,5: odds saturadas, no aprovechar como pesos. A07: R28 en 0/1/≥2 PCs fuera del intervalo: E0 **0,5769/0,4991/0,5147** (68/28/16 h); E1 **0,5845/0,5545/0,4764** (29/39/11 h). Es soporte proyectado, no efecto causal. A08: MSE de pendiente transversal T global→horaria **0,668→0,023** y **0,668→0,035** `(K/km)^2`, mejora 4/4 semanas; no es RMSE de T ni lapse rate vertical, pero justifica probar un módulo con control horario. A09: extremo de viento en 10/112 y 1/79 horas, explica **11,7 % / 1,7 %** de SSE U; no domina la pérdida total. A10: dispersión RH de pares cercanos vs lejanos cambia de orden según corte/lag (p. ej. 24–72 h E0 **7,053/11,720 pp²**, E1 **4,311/3,559 pp²**). No estimación de error irreducible.

`continuation4` corrió 04:33:38–04:33:47; `continuation5`, 04:35:41–04:36:04. C10 gana 3/4 semanas, pero la derrota E0 impide pasar la puerta; RMSE **7,134752 / 0,784234 / 1,433291 / 1,264254**. Ejecutar `continuation6` bajo `$run`, y `report`; la tabla maestra sigue local.

## Reanudación: bloque 7

G0/G1 y ventana E0/E1 igual que antes. No usar WRF en inferencia. R28 pareado y mezcla fija. Ataques al problema de información regional y estructura espacial, sin cambiar ventanas ni controles históricos.

- X02 (nuevo): en T directo corregir solo la proyección sobre DEM ortogonal a T GFS en cada hora, estimando por GFS la componente de pendiente residual respecto a la climatología horaria. Comparar con corrección constante por hora y con offset intacto. No introducir lapse rate físico ni entrenar sobre errores R28 in-sample.
- E07: atención cruzada global desde puntos 9 km a toda la rejilla GFS contra atención con máscara de los cuatro nodos bilineales de E05, con ponderación de distancia común y mismos parámetros. No repetir redistribución local E05.
- E08: ocho latentes entrenables comprimen los tokens GFS antes de cross-attention WRF; control ocho latentes formados por promedios de franjas en la rejilla GFS con la misma cabeza. No equivale a E07 sin cuello.
- H09: PCA de objetivos U/V por tres terciles DEM con rango ocho total por canal frente a tres franjas de latitud de igual población, y PCA global de igual rango. Usar la misma representación de entrada y mismo ridge. No seleccionar zonas por error.
- D11: ridge en el campo GFS completo con contracción de Sobolev discreta sobre coeficientes espaciales, implementada en la base coseno completa con penalización creciente en frecuencia. Control ridge isotrópico DCT de igual traza; no cambiar el rango. No es DCT sobre salidas WRF ni Laplaciano de sus celdas.

Resultados: X02 **0,548676** vs **0,548676** horario (ventaja real **+0,000000853**, offset **0,548657**); E07 **0,545954** vs **0,546880**; E08 **0,545706** vs **0,545628**; H09 **0,547449** vs latitud **0,547244** y global **0,547656**; D11 **0,547379** vs **0,548020**. A08 no se traduce en mejora con esta proyección residual de T. Los bancos topográficos mejoran sobre franjas pero no sobre PCA global. Ningún candidato pasa la puerta temprana. Ejecutar `continuation7` con `$run` y después `report`.

### Punto de continuidad de la sesión

Bloque 7 ejecutado 04:42:00–04:42:58 −05. Verificadas **33 pruebas dirigidas** y **143 IDs únicos**: **58** contrastes predictivos rechazados, **11** diagnósticos verificados, **11** bloqueos, **2** duplicados y **61** pendientes. Esta reanudación añadió **siete bloques de cinco contrastes** (30 predictivos, cinco diagnósticos; uno nuevo fuera de la cola original). A las 04:43:55 −05 quedan **5 h 57 min 46 s** hasta el horizonte de pared original. Sin promoción, nuevos scores C0–C2 ni certificación R28 integral. El mecanismo autorizado no mantiene un agente iterando entre turnos: no se deja un supervisor externo ni jobs desatendidos. Esto es una pausa de sesión, no agotamiento de presupuesto ni conclusión de la campaña. El siguiente bloque debe priorizar B05/B12, acoplamiento K10 e hipótesis espaciales pendientes que no dupliquen H01/H03/H09; mantener las puertas sin cambios.

## Reanudación desde `0e8a521`

Reloj al recibir la reanudación: 10:09:08 −05; 2 min 33 s hasta la reserva de verificación (10:11:41) y 32 min 33 s hasta el horizonte original (10:41:41). Controles cortos, CPU, soporte E0/E1, purga 24 h y mezcla gruesa U/V 25 %. B10: operador lineal condicionado por velocidad media GFS vía interacción tanh acotada, frente a igual modelo aditivo; no es el GP de temperatura B11 ni una puerta categórica. B12: misma función de coeficientes estacionales ajustada una sola vez por prefijo, extender linealmente la base cuadrática truncada una cuarta parte del tramo vs congelarla en el borde. I03, formulación cuadrática de desacuerdo de gradientes de dos mitades: coincide con `ridge(invariant=True)` de R31 salvo fuerza de penalización, se omite este diseño sin cerrar la familia I03.

B10 **0,548176484** vs **0,548012272** (Δ pareado **+0,000164212**), B12 **0,547894361** vs **0,547940086** (Δ **−0,000045725**), R28 **0,549516598** en las mismas 191 h. Ninguno escala. Reproducir con `continuation8` y `report` bajo `$run`.

- El piloto corrió 10:10:51–10:10:56 −05. Ambos candidatos ganan 1/4 semanas frente a R28; peores exclusiones semanales **−0,001672** para B10 y **−0,001975** para B12. RMSE RH/T/U/V B10: **7,134752 / 0,784164 / 1,440011 / 1,270206**; B12: **7,134752 / 0,784164 / 1,441563 / 1,271351**. Sin nueva comparación C0–C2.
- A las **10:11:41 −05** terminó la ventana experimental autorizada y comenzó la reserva de 30 minutos para verificar y publicar. Quedan **59 PENDING** de 143 IDs (**60 REJECTED**, **11 VERIFIED**, **11 BLOCKED**, **2 DUPLICATE**); no hay evidencia para marcar los pendientes como inviables. El clon limpio `0e8a521` confirmó de nuevo el bloqueo por importación de `train.agent_a.round8`, antes de leer datos. Sin trabajos activos ni supervisor nuevo.
- Próximo contraste ejecutable si se autoriza otra ventana: B05, operador estable más respuesta no lineal al estado de viento, con o sin componente estacional aditiva contraída. B05 no cambia pendientes por fecha como B12. Con el `$run` definido arriba: `& .\.venv\Scripts\python.exe -B -u -c $run train.agent_a.round32.continuation8 --b05`, luego `report`. Solo smoke sintético en la reserva; **sin score oficial ni estado `REJECTED` para B05**.

## Nueva ventana desde `fbc8592`

Inicio 10:18:10 −05; reserva nueva desde 12:08:10, horizonte 12:18:10. B05 ejecutado de inmediato: **0,548035781** vs **0,548036024** sin estación y R28 **0,549516598**. Sin escalamiento. No ampliar C10.

`geometry2` conserva E0/E1, purga 24 h, CPU y mezcla 25 %. C05: grafo fino a 9 km, tres saltos orientados por viento presente y desnivel frente a tres saltos con pesos simétricos; agregación discreta, distinta de un único pie semilagrangiano. C14: Green anisótropa de soporte global, dirigida por viento GFS actual, contra Green radial pareada y sin suavizado. C15: separar modos DCT bajos de detalle restante, alimentarlos con GFS suavizado y completo respectivamente, frente a un modelo libre de capacidad pareada con las dos vistas. H02: triangulación P1 con nudos adaptados vs uniformes a rango común, no FEM tensorial H01. H04: lifting por parejas locales, actualización ponderada por continuidad de elevación frente a Haar pareado, con idéntica contracción separada de escalas. D06: convolucionar procesos latentes con filtro espacial de DEM antes de mezclar con un segundo proceso RBF libre, frente a filtro geométrico uniforme. No requiere pesos externos ni variable física no observada. Smoke de perfiles constantes, bases, estabilidad por lote y kernels PSD; falsación según puerta previa.

`distribution2`: J02 flujo afín de dos acoplamientos cruzados por likelihood; J03 difusión latente condicional con calendario fijo y DDIM; J04 transporte por flow matching con interpolación rectilínea y Euler; cada uno frente a media puntual de las mismas entradas y refit pareado. Semilla 32, cuatro EOF U/V; en inferencia promediar 32 ruidos antitéticos comunes sin WRF ni queries acoplados. F11: NLL normal heterocedástico vs MSE en misma red de media y escala. J07: ridge bayesiano con ruido separado de leverage de coeficientes y contracción de la desviación en consultas de alto leverage vs la misma media sin contracción. D14: boosting de gradiente natural diagonal reducido, media/escala vs boosting de media con mismos árboles someros y updates; no repetir MDN ni cVAE. CPU, E0/E1, señales solo por media agrupada, no por likelihood. Smoke de inversión, invariancia de lote y estabilidad numérica.

Resultados `geometry2` (191 h): C05 **0,549093** vs **0,549001**, C14 **0,549061** vs **0,549050** (ancla **0,549024**), C15 **0,547995** vs **0,548139**, H02 **0,547339** vs **0,547426**, H04 **0,547971** vs **0,548007**, D06 **0,548179** vs **0,548125**. No pasa ninguno. C14 implementa una inclinación direccional del núcleo, no un tensor de dispersión identificado. C05 aprende la cabeza del grafo, no la topología. C15 fija 24 rasgos por rama frente a 48 libres, no iguala exactamente grados de libertad. H04 es lifting a un nivel; el último nodo, si sobra, recibe solo su media de prefijo en ambos brazos.

Resultados `distribution2` (191 h): J02/J03/J04 **0,547348/0,547481/0,547508** contra MSE **0,547104**. F11 **0,547118** vs **0,547104**; J07 **0,547495** vs **0,547497**; D14 **0,547293** vs **0,547295**. Frente a R28 **0,549517**, ninguna mejora. Para D14 se igualaron 36 pasos de árbol, no la cantidad de actualizaciones de media (18 frente a 36); no atribuir el resultado exclusivamente al gradiente natural. Las redes generativas pequeñas no tienen idéntico número de parámetros; la comparación considera información, latentes y presupuesto, y no certifica calibración. Ejecutar `geometry2` y `distribution2` con `$run`, luego `report`. Con B05 quedan 46 pendientes antes de auditorías nuevas.

`operators2` (preflight): E09 filtro local de cinco coeficientes generados con estado vs filtro estático; E10 modula toda una matriz latente de transferencia con actualización de rango dos, vs igual actualización constante (no FiLM); K10 intercambia latentes entre las cuatro ramas vs la misma conexión intra-rama. E15 prueba MLP sinusoidal condicionado por posición, DEM y GFS local vs SiLU con misma geometría y capacidad; sin prometer extrapolación subgrilla. E13 compara memoria diagonal multiescala frente a memoria de tasa común; tasas aprendibles, solo pasados causales con reinicio en huecos. E12 usa una sola matriz estable en ocho coordenadas elevadas no linealmente y cierre de un paso del propio estado GFS durante ajuste, frente a elevación lineal; no repetir DMDc de WRF ni prestar una observación WRF en ejecución. CPU, semilla 32, épocas fijas, E0/E1 y puerta intacta. Smoke de constancia y de aislamiento de consultas.

G09 `tabicl_adapt`: smoke CPU de fine-tuning de TabICLv2 con 48 filas sintéticas de ajuste y 16 de validación terminó en una época; 16 predicciones finitas y diferencia de lote unitaria 0. Piloto congelado: primer EOF U/V del residual directo, 144 filas de ajuste y 40 de validación interna forward, separadas 24 h; todos los normalizadores y el EOF se ajustan en las 144 filas. Comparar versión congelada del mismo checkpoint/contexto y ridge pequeño. Tres épocas, encoder de columnas/filas congelado, pérdida de validación interna, sin autodescarga ni telemetría. La validación interna puede elegir el estado del checkpoint original; comparar hash/parámetros realmente seleccionados y no confundir empate con adaptación.

G09 resultado E0/E1 **0,546516500** adaptado vs **0,546515433** congelado y **0,546715048** ridge; R28 **0,549516598**. E0 seleccionó el estado original (0 tensores cambiados); E1 sí adaptó (223 tensores distintos). Ganancia pareada **+0,000001067**, sin escalamiento. Se resolvió el bloqueo de entorno para este modelo en CPU. Ejecutar `tabicl_adapt` con `$run` y el entorno aislado registrado; no se publican pesos.

Resultados `operators2`, E0/E1: E09 **0,547210** vs **0,547192**, E10 **0,545188** vs **0,545247**, K10 **0,545138** vs **0,545524**, E15 **0,547431** vs **0,547537**, E13 **0,544656** vs **0,544662**, E12 **0,544862** vs **0,544842**. Ninguno pasa. El smoke inicial captó una lista sin convertir a array, corregida antes del piloto. E12 es un operador levantado contractivo con corrección mediante GFS actual, no una identificación espectral de Koopman. Ejecutar `operators2` bajo `$run`, luego `report`.

`transfer2`: I03 proyecta gradientes entre mitades de prefijo durante ajuste iterativo, contra promedio de mitades de igual coste, no la penalización cuadrática R31. I12 contrasta ordenar lotes por soporte calculado en prefijo vs orden aleatorio, sin quitar filas. F04 destila derivadas analíticas de un tutor RBF del prefijo en un alumno cuadrático con contracción; comparar el mismo alumno sin Jacobianos. F05 alinea vistas por CCA regularizada de ambas covarianzas y aplica la cabeza a PCs GFS, nunca a la vista WRF en consulta; control covarianza cruzada sin blanquear WRF. D10 estima prior t multisalida por reponderación de las filas de coeficientes vs ridge fijo; no ARD por grupo. H10 estima bases de salida de una matriz de rango bajo más dispersa robusta, predice el detalle con una cabeza separada; control PCA más la misma cabeza de detalle. Falsación habitual; se informa solo E0/E1. Basta CPU y no se usa ningún checkpoint.

Resultados `transfer2`: I03 **0,547775** vs **0,547833**; I12 **0,547799** vs **0,547800**; F04 **0,547837** vs **0,547835**; F05 **0,547891** vs **0,547818**; D10 **0,547784** vs **0,547824**; H10 **0,547761** vs **0,547724**. Ninguno pasa la puerta. F05 aproxima el blanqueo de ambas vistas: la covarianza de la entrada fue blanqueada por PC en ambos brazos y se cambia solo el blanqueo WRF. H10 prueba rango 12 con cuatro alternancias, no certifica una solución óptima de robust PCA. Ejecutar `transfer2` con `$run`, luego `report`.

`bayes2`, CPU E0/E1: D01 suma bayesiana de árboles de profundidad uno con backfitting de Gibbs, varianza de ruido fija y posterior promediado, frente a conjunto de árboles extremadamente aleatorios de profundidad comparable. D02 reemplaza los cortes duros por transición logística de ancho fijo dentro del mismo sampler. J10 usa un GP de media latente sobre EOF con una varianza de proceso por modo estimada en prefijo frente a una señal común, mismo ruido/mismo kernel; es una media regularizada, no calibración. J06 destila un prior amortizado de un estado discreto ajustado en etiquetas de prefijo, e integra la mezcla de cabezas, contra MoE aprendido solo por error de salida. F03 aprende discriminación contrastiva por vecinos WRF de prefijo con negativos en minibatch; control misma red sin pérdida auxiliar. F09 añade un contraste de velocidad U/V por subregión, no diferencia valle−cresta F08, frente a ajustar solo U/V. No privilegios en consulta; hipótesis de pilotos acotados, no versiones completas de todos los métodos.

`robust2`, CPU E0/E1, ablacione(s) pareadas de la misma red: I01 adversario por fila GFS con radio RMS fijo vs ruido de norma igual (aproximación robusta a transporte, no certificación DRO); I11 ruido en la dirección de diferencias GFS horarias reales estimadas en prefijo vs isotrópico (no equivale a la sensibilización lineal D15); F13 penalizar Jacobianos predictivos en direcciones débiles vs penalización isotrópica de igual traza, con la misma red no lineal; I07 penalizar norma espectral de matrices de tronco frente a regularización Frobenius normalizada; F12 igualar la covarianza de error de dos regímenes de viento en minibatches, no amplificar señal marginal; I05 combinación Pareto MGDA con piso para cada canal vs ERM; I06 proyectar conflicto grueso/fino en parámetros compartidos vs ERM en dos cabezas, distinto de I04 por canales. Semilla 32, 16 épocas, entradas causales, WRF solo etiquetas de prefijo. Sin pesos externos.

`hybrids2`: C12 equilibrio de anomalía U/V con relajación local positiva dependiente de viento vs tiempo constante, sin transferencia espacial ni T (no ampliar C10). K09 decide dirección de tres saltos de grafo a partir del viento actual vs promedio causal exacto 3 h; misma información al decodificador, no interpretar el promedio como advección observada. K07 aprende únicamente pesos de mezcla sobre tres resolventes de viento por consulta y canal, comparando con cabeza libre sobre las mismas entradas y campos; parámetros efectivos sin cierre atmosférico. K05 aplica solar a los coeficientes de una base vectorial geométrica, vs misma base con interacción deshabilitada; no aplicar otra tendencia libre B04. K04 aporta mensajes espectrales de grafos a una red local, comparando eigenbase DEM vs plana de igual rango. E11 tensor train separa latitud, longitud y canal con núcleos contraídos vs CP de pesos aproximadamente pareados. E04 tokeniza cada variable por separado en un mezclador cruzado inspirado en GNOT, junto con consultas WRF; control sin tipos de token de variable, mismo cuello. No se certifica equivalencia con implementación GNOT publicada. CPU, sin C3 y sin checkpoints externos.

Resultados `bayes2`: D01 **0,546902** vs árboles **0,547320**; D02 **0,547211** vs D01 **0,546902**; J10 **0,547453** vs **0,547457**; J06 **0,547201** vs **0,546989**; F03 **0,547028** vs **0,547000**; F09 **0,547209322** vs **0,547209343**. Resultado de D02 no domina al control no bayesiano; el bloque no pasa R28. Los árboles tienen una profundidad exclusivamente de uno; no es un BART de profundidad libre. F09 usa magnitud de la pareja de coeficientes anómalos, no velocidad observada en una estación. Advertencia de Joblib por detección de núcleos físicos en Windows sin efecto sobre finalización.

Resultados `robust2`: I01 **0,545853** vs **0,545715**; I11 **0,545555** vs **0,545715**; F13 **0,545703** vs **0,545706**; I07 **0,545565** vs **0,545652**; F12 **0,545630** vs **0,545625**; I05 **0,545662** vs **0,545625**; I06 **0,547295369** vs **0,547295781**. No pasan R28. Las diferencias horarias I11 son proxies de ruido en PC, no perturbaciones atmosféricamente válidas certificadas. I05 es un paso aproximado de mínimo gradiente con mezcla uniforme. Reproducir `bayes2` y `robust2` bajo `$run`, después `report`.

Resultados `hybrids2`: C12 **0,548000** vs **0,548019**, C13 **0,547354** vs **0,547276**, K09 **0,548015763** vs **0,548015756**, K07 **0,544303** vs **0,547641**, K05 **0,547155** vs **0,547110**, K04 **0,547909** vs **0,547847**, E11 **0,547349** vs **0,547469**, E04 **0,547306** vs **0,547237**. C13: base P1 proyectada, modos Galerkin generalizados vs geometría uniforme a rango 16. C12 emplea tiempos efectivos acotados definidos de antemano y aprende la cabeza, no identifica tiempos físicos. K09 promedia el viento para orientar los saltos; la cabeza no recibe explícitamente ese promedio en el brazo de viento actual, por lo que el contraste cambia también la información temporal accesible al operador. Ningún brazo supera R28.

Resultados `structure2`: H05 **0,547493** vs **0,547312**, H07 **0,547759** vs **0,547826**, H08 **0,547679** vs **0,547780**, J09 **0,548058** vs **0,548054**, K01 **0,547339** vs **0,547253**, K03 **0,547433** vs **0,547410**, F14 **0,547632** vs **0,547628**, J08 **0,547689** vs **0,547678**. H05 cambia elongación y orientación frente a envolvente isotrópica con portadora fija, no a una familia ortogonal certificada. J08 utiliza evidencia suavizada con temperatura prefijada, no un likelihood independiente por píxel ni evaluación prospectiva; solo contrasta pesos en la media. F14 aprende λ dentro del prefijo, sin usar la evaluación. No pasan la puerta. Ejecutar `hybrids2` y `structure2` bajo `$run`, después `report`.

### Cierre del cribado de la cola registrada

De las **59 entradas** abiertas al iniciar esta ventana, **55** se probaron en pilotos pareados y **4** no superaron un requisito previo: **G14** trazabilidad geotemporal, **G15** licencia y trazabilidad del checkpoint, **K02** falta de señal o complementariedad previa, **K06** falta de backbone aprobado. Cola acumulada de 143 IDs: **115** diseños predictivos rechazados, **11** diagnósticos verificados en su alcance, **15** bloqueados, **2** duplicados, **0** pendientes. Esto cierra la cola viable registrada, no descarta todos los diseños posibles de cada familia. No se alcanzó 0,60; no se promovió ni se evaluó ningún diseño nuevo en C0–C2.

| Mejores candidatos de esta ventana (E0/E1, 191 h) | Score | Δ vs pareado | Δ vs R28 | Semanas ganadas vs R28 | Peor exclusión vs R28 |
|---|---:|---:|---:|---:|---:|
| C05, transporte dirigido | 0,549092698 | +0,000091897 | −0,000423900 | 2/4 | −0,000748 |
| C14, Green dirigida | 0,549061103 | +0,000010925 | −0,000455496 | 2/4 | −0,000796 |
| D06, procesos convolucionados | 0,548178540 | +0,000053400 | −0,001338059 | 1/4 | −0,001630 |
| J09, bootstrap condicionado | 0,548058006 | +0,000004202 | −0,001458592 | 1/4 | −0,001789 |
| B05, estacionariedad parcial | 0,548035781 | −0,000000243 | −0,001480817 | 1/4 | −0,001820 |

El candidato C05 modifica RH/T, no U/V: RMSE **7,150202 / 0,786408 / 1,433291 / 1,264254**, frente a **7,134752 / 0,784164 / 1,433291 / 1,264254** de R28 en E0/E1. C10 continúa como candidato más cercano a R28 en la campaña (**0,549508168**, todavía inferior); no se amplió. El campeón histórico de C0–C2 sigue siendo R17 **0,495746645**. R28 **0,494755839** en C0–C2 sigue siendo un control con cachés, no una validación independiente ni un pipeline autónomo.

La última tanda terminó a las **10:38:25 −05**, **20 min 15 s** después de abrir la ventana. No se agotaron los 120 minutos: el cribado terminó por resolución de entradas, no por un fallo del entorno ni por los resultados negativos iniciales. Se separó la verificación de los ajustes, sin usar la reserva para nuevos pilotos. Se recalcularon RMSE y scores de los 10 artefactos de la ventana desde SSE por hora, se cotejaron exclusiones semanales de la tabla y pasaron **43 pruebas dirigidas**. El clon limpio del checkpoint intermedio `2a25524` volvió a fallar antes de leer datos por falta de `train.agent_a.round8`; sin certificación autónoma. `RESULTS.csv` queda local, reproducible con `report`. Sin jobs activos, datasets, pesos ni predicciones publicados.

`structure2`: H05 contrasta un marco direccional localizado, inspirado en shearlets, vs átomos isotrópicos de igual número y escalas; no afirma ser transformada shearlet exacta. H07 combina diccionario global y diccionarios locales de residuo vs diccionario global a igual número total de átomos; ambos ajustan los códigos solo con WRF de prefijo. H08 PCA compleja U+iV, subespacio cerrado a rotación conjunta de componentes, vs EOF real de igual dimensión. K03 compara un metamodelo de árboles bayesianos de profundidad uno para interpolar parámetros efectivos del resolvente vs ridge sobre la misma etiqueta auxiliar de prefijo; inferencia no ajusta contra WRF. K01 aprende tronco espacial y branch juntos en prefijo, congela tronco y compara cabeza kernel bayesiana con contracción de incertidumbre vs cabeza neural. F14 optimiza una λ por derivada implícita de cresta respecto al error de un bloque interno purgado vs λ fija. J08 promedio con pesos de evidencia del mismo bloque interno vs media fija de los mismos miembros. J09 bootstrap Bayes por bloque condicionado a régimen GFS vs inversión de pesos no condicionada, igual número de réplicas y sin etiquetas de consultas. CPU y puerta original; sin C0–C2 nuevos.
