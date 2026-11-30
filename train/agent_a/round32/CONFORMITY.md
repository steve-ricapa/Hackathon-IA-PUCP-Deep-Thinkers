# Conformidad R32

Solo train oficial y estáticos oficiales. Se reutiliza el lector acotado de R27 y se recortan arrays de los pilotos antes de C0. R28 es un comparador local con cachés verificadas, no una ruta autónoma. Los diagnósticos posteriores, si se autorizan por el diseño congelado, nunca ajustan transformaciones ni seleccionan candidatos. No C3, test, GFS futuro, pseudoetiquetas ni WRF de evaluación como predictor. CPU para primera iteración. Sin descargas de datos, inferencia remota o modificación de `train/shared`.

## Checkpoints

Estado inicial: no pasan a ejecución sin confirmar licencia de código/pesos, linaje específico, contaminación y entorno. R31 verificó bases §7.a/7.d, pero no texto específico de Kaggle: resultados locales no implicarían elegibilidad. Poseidon conserva el bloqueo de licencia completa de código; ClimaX conserva el bloqueo de procedencia/variables. Los bloqueos pendientes no son resultados de rendimiento.

| ID | Evidencia documental | Decisión inicial |
|---|---|---|
| G01 | `hzk17/DPOT@2adec1cf9a55942f1456aa7463cd7ade908398d0`, ficha Apache-2.0 y `model_Ti.pth` **90.475.962 B**; menciona PDEBench/PDEArena. La consulta a la API de licencia del repositorio no devolvió licencia. | No descargar hasta acreditar código y correspondencia receta/pesos. |
| G03 | `PolymathicAI/multiple_physics_pretraining`: código MIT y pesos Ti/S/B/L enlazados en Drive. | Falta verificar licencia y hash por archivo de pesos; no descargar datasets. |
| G04 | Endpoint de licencia GitHub devuelve 404, coherente con R31. | BLOCKED_LICENSE; no inferencia. |
| G05 | `nvidia/Kumo-Tabular@c5893d418e162b9f841ae179dc767afefff73831`, `openmdw-1.1`. | No se verificó ruta local Turing; no forzar kernels. |
| G06 | `Layer6/TabDPT` ficha Apache-2.0. | Pendiente inventario de preentrenamiento real, no ejecutar sin trazabilidad. |
| G07 | Índice oficial ofrece Torch 2.10.0 CUDA 12.6 para Windows CPython 3.12. Wheel CPU `2.10.0+cpu` instalado en destino privado, importado con éxito; SDPA sintético `(1,2,3,4)` pasó. La receta oficial de `mitra-finetune` pide CUDA y su runner importa AutoGluon y TabArena. | Cambio de evidencia respecto a R31: existe un wheel y funciona SDPA en CPU. Eso no es smoke de Mitra ni resuelve CUDA, el stack completo o elegibilidad; no se cargaron pesos. |
| G10 | Licencia EXAONE 1.2-NC autoriza competición no comercial, con límites para producto, salida y distribución. | Bloqueado para esta línea hasta verificar carácter no comercial y uso posterior. |
| G11 | Google TabFM 1.0.0 ficha describe corpus sintético, código Apache-2.0 y pesos con licencia no comercial propia. | BLOCKED_LICENSE para producto sin revisión adicional. |
| G12 | Prithvi WxC downscaling publica `config.yaml` con `type: merra2`. | BLOCKED_PROVENANCE; no pesos, climatologías ni auxiliares. |

Reanudación `034dca0`: B03/B06/C04/C06/D05 y E02/E03/E06/D08/D12 se limitan a E0/E1 con purga 24 h en CPU; las transformaciones se ajustan por prefijo y las características de predicción no leen WRF. Se verifica el hash del prefijo preexistente de R28 hasta C2 para autenticación del control y se restringe el ajuste a E0/E1. G01/G03/G04 permanecen bloqueados; no se descargaron pesos ni se infirió con ellos en esta reanudación.

Mismo preflight para B11/C09/H01/K12/D03. Los mapas de relieve/cielo provienen exclusivamente del DEM oficial y la noche se calcula geométricamente; no representan radiación observada. La selección de bisagras y subespacios solo accede a etiquetas del prefijo purgado.

C10/K08/F08/D09/I08 mantienen el preflight. La recurrencia térmica usa GFS presente y estado previo propio, y reinicia en huecos; WRF solo es etiqueta o climatología del prefijo. No se infiere humedad específica ni radiación.

F02/F10/I09/I10/J05: ajustes exclusivamente CPU desde cero. No se ocultan ni usan etiquetas de evaluación en predicción; el posterior cVAE recibe WRF solo en ajuste, el camino de evaluación usa únicamente el prior GFS y 32 muestras antitéticas reproducibles.

A04/A07/A08/A09/A10 son diagnósticos tempranos retrospectivos. Ninguna odds ni etiqueta de evaluación ajusta pesos de predicción. Los campos archivados se leen por hash y las salidas de inferencia quedan privadas.

X02/E07/E08/H09/D11 mantienen CPU, soporte y cortes tempranos. La proyección de temperatura usa DEM y T GFS actual para cada consulta; su regresor se ajusta con WRF del prefijo. La atención no cruza horas ni lotes. No se descargaron nuevos pesos ni se abrió C3, test o leaderboard.

B10/B12: solo CPU y prefijos purgados E0/E1. B10 usa velocidad GFS contemporánea; B12 solo fecha disponible en emisión. Sin ajustes de escala/knots sobre los bloques evaluados. No se amplió C10 ni se descargaron pesos. Las hipótesis de checkpoints pendientes no obtienen conformidad por falta de tiempo; conservar su estado anterior.
