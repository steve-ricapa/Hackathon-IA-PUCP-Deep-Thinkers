# R31 · progreso de Steve

## Protocolo previo

- A: inventariar fuentes de importación en refs autorizadas y workspace. Verificar identidad con blobs, no deducirla de nombres. Probar arranque limpio por separado del replay histórico. No publicar cachés ni alterar `train/shared`.
- B: mismo soporte cada 3 h UTC, SSE float64 y RMSE por canal. Comparar cambios de dispersión y sesgo de los mismos predictores entre paneles. En evaluación fija, ridge de diseño idéntico: historial remoto vs reciente de igual tamaño y prefijo completo, purga 24 h. Sensibilidad a duplicados solo durante ajuste, sin imputar ni retirar objetivos.
- C: primer piloto H2 con cada estado horario como una observación, objetivo conjunto U/V grueso 9 km y complemento fino fijo. Contrastar ridge, PLS, KRR, vecinos y Extra Trees sobre mismo diseño y mismos campos. Panel temprano para decisión; solo abrir histórico para configuraciones congeladas que tengan una señal defendible. No extrapolar capacidad causal u operativa a partir de la proyección de WRF de evaluación.
- Si no supera al menos +0,005 al mejor control directo temprano y no mejora R28 en E0/E1, no ampliar la familia sin una prueba explícita de complementariedad. Reportar negativo e inconcluso por separado.

**Controles congelados antes de ajustar:** usar offset de climatología WRF más anomalía bilineal GFS, diseño `[t,t−1,t−2]` sobre el soporte bilineal de WRF y reloj UTC. El predictor sustituye solo la banda gruesa de U/V; para comparar todos los métodos en P0/E0/E1 se conserva el mismo complemento del offset. E0/E1: además sustituir la banda en R28 al 25 % fijo; R10 es referencia archivada, no un kernel reajustado. H1 piloto: ridge sobre el mismo diseño con penalización de discrepancia entre momentos `E[x·error]` de las dos mitades cronológicas, sin variar pesos de ejemplos ni inferir una puerta de régimen; comparar a ridge de igual dimensión. H3 no se activa sin ventaja frente a lineal local R10/R20. H4 lineal con diferencias de errores solapa sustancialmente con GLS de R13 (`e_t−φe_s`); no se repite sin hipótesis adicional que lo distinga. Un árbol conjunto por estado horario es distinto del LightGBM punto–hora, y puede falsarse con KRR y vecinos sobre el mismo diseño, no contra los scores históricos de LightGBM.

## Iteración 1 · A/B, pilotos H1/H2 y TabICLv2

- `lineage`: ajuste de 18 candidatos R7-B C0–C2 en ruta privada inicialmente vacía, 139,96 s; diferencia máxima **0** en los tres cortes y verificación de hashes de estados; replay 7,51 s. Blob histórico de R7-B `e8e5866bc3f4ebdc50a984d5d94101728b8c5be8` coincide con el worktree legado. `train/shared/{data,geo,metrics,preprocess}.py` coinciden con la rama local histórica; `starter.py`, `training.py`, R8 y `round26/r3.py` existen localmente pero no en las refs Git examinadas. Sin importar aproximaciones ni cambiar `train/shared`. El clon limpio de `be9876a` falla en `train.agent_a.round8` antes de datos. R3 tardío y el roster privado, R10 y el DAG/export aún bloquean una certificación desde cero; se conserva solo el control con cachés.
- `diagnose`: R28/Starter/A1/R30 LR-direct (comparador histórico, no selección nueva), E0/E1 **0,549517/0,527528/0,533741/0,493837** y C0–C2 **0,494756/0,457778/0,472431/0,400278**. RMSE histórico de A1 9,3542/0,8895/1,6250/1,4693 y R30 10,5212/1,0900/1,7852/1,6482. RMS de anomalía WRF RH **9,29/8,88/12,75/23,33/27,61 pp**; el p90 viento WRF sube **5,81/5,63→6,09/6,21/6,39 m/s**, GFS **3,14/3,05→3,13/3,22/3,35 m/s**. No son efectos identificados ni una prueba de normalización errónea. Replay R30 reconstruido en CPU con SSE por hora cotejada contra GPU; desglose UTC/región/ángulo/grueso-fino queda privado. Coste **25,95 s, 1.827 MiB RSS**.
- `pilot`: H1 momentos **0,418530** vs ridge **0,420435**; H2 Extra Trees **0,478075**, KRR **0,478129**, vecinos **0,471746**, PLS **0,468880** en P0/E0/E1. Mezclas E0/E1: Extra Trees **−0,001117**, KRR **−0,000407** vs R28. Extra Trees empeora RMSE U/V de la mezcla en **+0,0060/+0,0046 m/s**. No pasan a histórico. Ridge curva histórica remoto/reciente/completo **0,144674/0,334328/0,342499** sobre el mismo soporte; quitar duplicados **0,342499** y primeras filas tras hueco **0,342178** (su contexto pasado sigue permitido). El prefijo completo gana los seis cortes; la cercanía ayuda a igual n en cinco. Es sensibilidad de una receta (clima/normalización se recalculan con cada muestra), no diagnóstico causal puro. No escalar a más regímenes o árboles. **49,16 s, 1.881 MiB RSS**. H3/H4 no ejecutados por solapamiento.
- `foundation` A: 32 PC de entrada y 4 de salida, reconstrucción gruesa absoluta U/V, mismo detalle fino. E0/E1 reemplazo TabICL **0,473548** vs KRR **0,476341**; mezcla 25 % **0,546201** vs KRR **0,546675** y R28 **0,549517**. B (`--residual`), E0 OOF con purga de 24 h → E1: mezcla **0,552447** vs KRR **0,552491** y R28 **0,553176**. Semilla 31, un estimador, FP32, no fine-tuning; se probó independencia de lote. Sin extensión a C0–C2. Checkpoint `jingang/TabICL@4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt`, SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`; pesos/código BSD-3-Clause, [preentrenamiento sintético](https://proceedings.mlr.press/v306/qu26a.html). Smoke 5,43 s, 189,4 MiB CUDA.

Comandos (workspace histórico; añadir `--audit` en `lineage`, `diagnose` y `pilot`, y `--residual` para TabICL B):

```powershell
$env:OPENBLAS_NUM_THREADS='2'; $env:HF_HUB_OFFLINE='1'; $env:HF_HUB_DISABLE_TELEMETRY='1'
$run='import sys,runpy; from pathlib import Path; sys.path.extend([str(Path(sys.base_prefix)/"Lib"/"site-packages"),".private/experiments/round31/public/lib"]); runpy.run_module("train.agent_a.round31."+sys.argv.pop(1),run_name="__main__")'
.\.venv\Scripts\python.exe -B -u -c $run lineage --audit
.\.venv\Scripts\python.exe -B -u -c $run diagnose --audit
.\.venv\Scripts\python.exe -B -u -c $run pilot --audit
.\.venv\Scripts\python.exe -B -u -c $run foundation
```

Entorno público aislado: `pip --isolated install --no-deps --only-binary=:all: --target .private/experiments/round31/public/lib tabicl==2.2.0 einops==0.8.2`. No se cambió `.venv`. Se verificaron las [bases 1.3 del organizador](https://drive.google.com/file/d/1O0cks2-KBW8M9Hs8cqAbpCTM1IK7_u6H/view) (§7.a/7.d; SHA-256 `d3f0dcd21e7815ff7fdb47a1cc59f98c0457ecbd6dd962e80e0f22de6a68886b`). La pestaña pública de reglas Kaggle no entregó su texto en lectura sin sesión. Se limita la ejecución a pilotos **locales** con pesos públicos de procedencia sintética documentada y sin datasets adicionales; **no** se afirma aprobación para competir en Kaggle.

## Cola de modelos públicos

| Modelo | Estado |
|---|---|
| P1 TabICLv2 | REJECTED (A y B: inferior a KRR y R28) |
| P2 Mitra-v2 | PENDING |
| P3 LimiX-2M / 16M | PENDING |
| P4 TabPFN v2 / 3.5 Fast / 3.5 | PENDING |
| P5 Poseidon-T | PENDING |
| P6 Chronos-2-Synth | REJECTED (piloto verificado; sin ventaja sobre control temporal) |
| P7 ClimaX | PENDING |

Verificar bases de la competencia, checkpoint exacto, licencias de código y pesos, procedencia y posible contaminación antes de descargar pesos o ejecutar modelos. Sin datasets externos, APIs, credenciales ni aceptación de términos. Los brazos tabulares elegibles compartirán base PCA de ajuste, 4 modos U/V, comparadores y soporte; cada consulta debe ser invariante al acompañamiento de otras filas de evaluación o emitirse separadamente. Arranque sintético local antes de exponer datos oficiales; entorno aislado y GPU secuencial bajo `gpu.lock`.

P6: generar auxiliares GFS a +1/+2/+3 **pronosticados**, no observados, a partir de ventanas causales de 24 h y cuatro cuadrantes del soporte WRF. Procesar cada ventana como serie multivariada independiente; huecos como NaN. Comparar la misma cabeza gruesa ridge y el mismo diseño que agrega extrapolación lineal no preentrenada de igual dimensión, y un control sin auxiliares. E0/E1 y P0; no C0–C2 si blend no gana al control histórico en temprano.

`temporal`: completó smoke e inferencia; mezcla E0/E1 **0,546766** frente a extrapolación **0,546767**, sin auxiliar **0,546756** y R28 **0,549517**. Solo el acoplamiento a esta cabeza lineal queda descartado, no el preentrenamiento de series en general. `[autogluon/chronos-2-synth@3607918a9fd027d5c465d8213e46b98e2c041cea]` [ficha](https://huggingface.co/autogluon/chronos-2-synth), Apache-2.0 para pesos y código, exclusivamente series sintéticas según el proveedor; SHA-256 `920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e`. Smoke 2,22 s, 472,3 MiB CUDA, auxiliares 10,34 s. Con `chronos-forecasting==2.3.2` y `accelerate==1.13.0` en `public/chronos-lib`, hubo dos fallos de importación (`torchvision::nms`, `WinError 127` en `torchaudio`); resueltos anteponiendo en `sys.path` los wheels oficiales aislados `torchvision==0.22.1+cu126` y `torchaudio==2.7.1+cu126` para `torch==2.7.1+cu126`. Ambos se instalaron en destinos privados separados, no en `.venv`.
