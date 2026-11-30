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

### Reproducción local

Con las fuentes y cachés del workspace histórico. Los módulos escriben arrays de SSE y diagnósticos solo en `.private/experiments/round32`; `report` genera agregados publicables. No se puede ejecutar el linaje R28 desde un clon limpio de esta rama.

```powershell
$env:OPENBLAS_NUM_THREADS='2'
$run='import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module(sys.argv.pop(1),run_name="__main__")'
foreach ($m in 'shift','seasonal','terrain','stats','neural','hybrid','report') {
  .\.venv\Scripts\python.exe -B -u -c $run "train.agent_a.round32.$m"
}
.\.venv\Scripts\python.exe -B -c $run unittest -q train.agent_a.round32.test_round32
```
