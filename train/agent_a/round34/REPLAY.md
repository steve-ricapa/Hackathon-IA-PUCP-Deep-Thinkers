# R34 · reproducción privada

Desde la raíz del repo y el mismo entorno histórico Windows/Python 3.12. Las rutas físicas reutilizan el WindNinja portátil de R33; no reinstalar el motor ni modificar `.venv`. Si se dispone de un entorno dedicado con NumPy, SciPy, rasterio, pyproj, `python -B -u -m train.agent_a.round34.run <etapa>` funciona sin el adaptador de paths. Si se usa el entorno histórico mixto de R33:

```bash
R='import sys,runpy; from pathlib import Path; sys.path.extend([".private/experiments/round33/geo-deps",str(Path(sys.base_prefix)/"Lib"/"site-packages")]); runpy.run_module(sys.argv.pop(1),run_name="__main__")'
export OPENBLAS_NUM_THREADS=2
py=.venv/Scripts/python.exe
for stage in diagnostics smoke pilot full bank lags evaluate audit-mechanisms predict; do
  "$py" -B -u -c "$R" train.agent_a.round34.run "$stage" || break
done
"$py" -B -u -c "$R" unittest -v train.agent_a.round34.tests.test_round34
```

Separar los comandos largos; reservar al menos 15–25 min de timeout exterior para cada panel completo frío en esta máquina. La interrupción deja simulaciones individuales válidas reutilizables. `smoke` no requiere caché ni datos oficiales. `pilot`/`full` precisan R33 `full.npz` y las simulaciones originales de R33 para M00; si una clave no coincide, **no** regeneran ese control. `bank` usa las mismas claves M00 y sólo añade escenarios. `evaluate` añade los físicos que existan (puede ejecutarse independientemente de WindNinja para fase/región). Para replicar el panel completo, ejecutar los tres comandos físicos oficiales y luego `evaluate`, exigir que estén las filas `physics_joint` y `scenario_bank_9km`. `diagnostics`, `lags`, `evaluate`, `audit-mechanisms` y `predict` necesitan además D/P histórico `train/agent_a/round16/operators.py`, no versionado aquí, y R28 `base.json` más `base/E0.npz`, `base/E1.npz`. Nunca usar una caché tardía para sustituir OOF.

`evaluate` congela en `frozen.npz` el híbrido de cinco brazos, la amplitud armónica, sus bases y coeficientes. `predict` recarga ambos y comprueba paridad con `hybrid-reference.npz`; los dos archivos son privados. Usa los factores remapeados de `full.npz` y R28 archivado, no llama el solver durante la recarga. No constituye inferencia autónoma de R28 ni certificación del producto. El panel sin Y se puede suministrar con el NPZ de prefijo de R33: `times` y `X` en el formato oficial, sin miembro `Y`, sin `test.npz`. El smoke del clon se verificó con NumPy 2.2.6, SciPy 1.18.1, rasterio 1.4.4 y pyproj 3.7.2.
