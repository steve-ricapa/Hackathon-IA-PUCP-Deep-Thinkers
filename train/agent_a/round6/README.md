# Reproducción local: R4/R5 y segundo envío

El envío `58899017` usa el ensemble congelado de R3 más `0.25 ×` una corrección
de U/V por píxel (ridge `2.0 × n`, entradas GFS causales `[2,1,0]`, dinámica
local), ajustada exclusivamente con `WRF − R3` histórico fuera de muestra de
C0/C1/C2. RH y T se conservan tal cual del primer CSV. Se reutilizan las 24
redes y el ajuste EOF de R3 ya entrenados sobre todo el train; antes de generar
el segundo CSV se comprueban los hashes del primer envío, checkpoints,
normalizador, datos de ajuste y fuentes de inferencia.

R5 se reproduce con el R4 fijo y `0.20 × (espectral − R4)` solo en U/V. El
modelo espectral usa DCT 8×8 de entrada, 24×16 de salida, ridge `0.40 × n`
y los mismos lags. Se auditan las predicciones archivadas de C0–C2 y se
reajusta la regresión espectral solo con fechas anteriores a C3 para ese
replay, sin cambiar pesos ni receta. C3 es histórico, no un holdout independiente.

Desde la raíz del proyecto original, con el entorno, módulos previos y
artefactos privados conservados (no es reproducible desde un clon vacío):

```powershell
.\.venv\Scripts\python.exe -B -m train.agent_a.round6.competitive verify
.\.venv\Scripts\python.exe -B -m train.agent_a.round6.competitive build
.\.venv\Scripts\python.exe -B -m train.agent_a.round6.submit_once status
```

El replay lee los artefactos históricos de R4/R5 en el worktree hermano
`Hackathon-wind-optimization`, sin modificarlos. La salida queda en
`.private/submissions/round5-v2/`; el nombre del directorio identifica la
evaluación de R5 y no el modelo enviado (R4). La orden `status` es de solo
lectura. No repetir el envío. No versionar artefactos de `.private/`.

Para R6, `train.agent_a.round6.report` audita corridas concluidas. El
controlador `train.agent_a.round6.priority` reutiliza ajustes terminados,
archiva ajustes incompletos del propio agente y limita la ejecución a 45
minutos de reloj, incluida la espera del bloqueo. Ejecutarlo solo cuando
no haya otro proceso de entrenamiento de A escribiendo esos experimentos.
Compara LOCAL, GLOBAL e HYBRID con capacidad ajustada; prueba W60 sobre el
mejor y confirma más semillas solo si supera la referencia agrupada y en
al menos dos cortes. El controlador no consulta C3 ni realiza envíos.
