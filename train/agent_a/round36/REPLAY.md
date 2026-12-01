# R36 · reproducción privada

Windows/Python 3.12, desde raíz, con entorno existente R33/R35 sin instalar paquetes en `.venv`:

```bash
R='import sys,runpy;from pathlib import Path;sys.path.extend([".private/experiments/round33/geo-deps",str(Path(sys.base_prefix)/"Lib"/"site-packages")]);runpy.run_module(sys.argv.pop(1),run_name="__main__")'
export OPENBLAS_NUM_THREADS=2
py=.venv/Scripts/python.exe
"$py" -B -c "$R" unittest -v train.agent_a.round36.test_round36
for step in oracle-early oracle-history models predict r10 table; do
  "$py" -B -u -c "$R" train.agent_a.round36.run "$step" || break
done
"$py" -B -u -c "$R" train.agent_a.round36.a1
```

`oracle-history` es **diagnóstico**, no recordatorio de abrir nuevos cortes de modelos. Se congela el hash de los archivos de protocolo/código **en el entorno que corre el diagnóstico** antes de leer C; una copia con finales de línea distintos no coincide con ese manifiesto y debe usar un destino de verificación aislado. Usa `data/{train,static}.npz` oficiales, D/P `train/agent_a/round16/operators.py` y el manifiesto R28 con `base/{E0,E1,C0,C1,C2}.npz` para ambos diagnósticos. Las ejecuciones `models` y `predict` usan sólo E0/E1. `predict` puede ejecutarse con el NPZ de prefijo sin miembro `Y`; compara las ramas relativa y cuerda compleja y sus mezclas con referencias privadas.

`r10` necesita fuentes locales de R8/R9/R10, pesos MKL/artefactos `low8` de R10 y dependencias históricas. `a1` necesita el modelo nativo `StarterCNN`, normalizador e21, checkpoint y predicciones que el manifiesto identifica. No copiar esos árboles ni artefactos al Git sin autorización separada. `.private/experiments/round36/RESULTS.csv` reúne oráculos, modelos y R10; el diagnóstico de A1 queda en `a1.json`. No abrir un dataset de test reportando paridad.
