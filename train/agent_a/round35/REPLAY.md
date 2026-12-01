# R35 · reproducción privada

Windows/Python 3.12. Usar el entorno histórico sin instalar dependencias sobre él, desde raíz:

```bash
R='import sys,runpy; from pathlib import Path; sys.path.extend([".private/experiments/round33/geo-deps",str(Path(sys.base_prefix)/"Lib"/"site-packages")]); runpy.run_module(sys.argv.pop(1),run_name="__main__")'
export OPENBLAS_NUM_THREADS=2
py=.venv/Scripts/python.exe
"$py" -B -c "$R" unittest -v train.agent_a.round35.tests.test_round35
for stage in oracle models deepen predict audit-history r10; do
  "$py" -B -u -c "$R" train.agent_a.round35.run "$stage" || break
done
```

- Datos: `train.npz` oficial, `static.npz`, código D/P histórico `train/agent_a/round16/operators.py`, código R33/R34 y `.private/experiments/round28/base.json` más `base/E0.npz`, `base/E1.npz` con los SHA registrados. NumPy 2.2.6, SciPy 1.18.1, rasterio 1.4.4, pyproj 3.7.2. No requiere ejecutable WindNinja, ni datos externos. El ajuste neuronal pequeño usa NumPy/SciPy; no requiere GPU.
- `oracle` y `models` guardan `oracles.json`, `models.json`, `RESULTS.csv`, `frozen-regime.npz`, `reference-regime.npz`; `deepen` añade `deep.json` y sus filas. Ejecutar en ese orden para que el CSV incluya todos los paneles principales. `audit-history` produce `history.json`; `r10` produce `r10.json` (necesita el árbol local histórico R8/R9/R10 y manifiestos/archivos tempranos de R10, además de la biblioteca Torch existente para importar R10, sin cómputo CUDA). No copiar archivos privados al repositorio Git.
- `predict` recarga la receta sectorial 4+calma y el ridge absoluto convencional con sus pesos OOF fijos. Verifica paridad absoluta y de ambas mezclas con estados congelados. Se puede proporcionar el bundle sólo `times/X` de R33 sin `Y`. No invoca ajuste ni importa los módulos de ajuste histórico R8/R10, y no usa WRF como entrada. Sí necesita el banco de predicciones R28 y D/P histórico aportados en privado. Esto **no** certifica R28 autónomo ni valida ejecución operacional.
- Diseño congelado en `EXPERIMENTS.md` y código (`3 h`, `60°`, `0,3 m/s`, 12 regiones, 25 % de área; foco multitarea con 64 épocas, anchos 16/40, semillas 35/135/235). No hay candidato congelado para apertura C; las salidas tempranas son exploratorias.
