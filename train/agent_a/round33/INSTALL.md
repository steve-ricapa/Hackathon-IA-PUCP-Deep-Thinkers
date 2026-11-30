# R33 · instalación y reproducción

Windows x64, Python 3.12. Instalar sólo software en destinos privados. No instalar WSL ni ejecutar el instalador global de WindNinja. Extraer el ZIP oficial (186.385.795 bytes, SHA-256 `ef08ceb9c95430674a6f047fe2ac4f6cb06e160a3dfc9499644873056b58ed48`), luego extraer el contenido NSIS con 7-Zip local a `.private/tools/windninja/portable`. El CLI queda en `bin/WindNinja_cli.exe`, SHA-256 `3b168e9b2e57e830d295d76e87ac548018bf7e20f45a22c8af76a31b5a68a79f`. Conservar también `bin` y `share`, no mover el EXE solo. El adaptador comprueba dicho hash.

```powershell
$root='.private/tools/windninja'
New-Item -ItemType Directory -Force $root | Out-Null
$exe=Join-Path $root 'portable/bin/WindNinja_cli.exe'
if (-not (Test-Path $exe)) {
  $zip=Join-Path $root '4.0.0.zip'
  if (-not (Test-Path $zip)) {
    Invoke-WebRequest 'https://github.com/firelab/windninja/releases/download/4.0.0/firelab-WindNinja-4.0.0-win64.zip' -OutFile $zip
  }
  if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne 'ef08ceb9c95430674a6f047fe2ac4f6cb06e160a3dfc9499644873056b58ed48') { throw 'Bad archive' }
  Expand-Archive $zip -DestinationPath (Join-Path $root '4.0.0') -Force
  & 'C:\Program Files\7-Zip\7z.exe' x (Join-Path $root '4.0.0/WindNinja-4.0.0-win64.exe') '-o.private/tools/windninja/portable' -aos
  if ($LASTEXITCODE) { throw 'WindNinja extraction failed' }
}
if ((Get-FileHash $exe -Algorithm SHA256).Hash.ToLower() -ne '3b168e9b2e57e830d295d76e87ac548018bf7e20f45a22c8af76a31b5a68a79f') { throw 'Bad CLI' }
py -3.12 -m venv .private/r33-venv
$python='.\.private\r33-venv\Scripts\python.exe'
& $python -B -m pip --isolated install --only-binary=:all: 'numpy==2.2.6' 'scipy==1.18.1' 'rasterio==1.4.4' 'pyproj==3.7.2'
if ($LASTEXITCODE) { throw 'R33 dependencies failed' }
$env:OPENBLAS_NUM_THREADS='2'
& $python -B -m unittest -v train.agent_a.round33.test_round33
foreach ($stage in 'smoke','pilot','library','full','operator','reduced','flat','sensitivity','cfd') {
  & $python -B -u -m train.agent_a.round33.run $stage
  if ($LASTEXITCODE) { throw "R33 $stage : $LASTEXITCODE" }
}
```

Usar `data/train.npz` y `data/static.npz` oficiales en el directorio raíz; `smoke` no usa datos del concurso. Las demás etapas físicas leen sólo `times`, `X` y los estáticos. Para `full` dejar al menos 300 s de timeout exterior; para `cfd`, al menos 600 s desde caché vacía. Repetir el mismo comando tras una interrupción reutiliza las simulaciones compatibles; los logs de intentos fallidos se conservan. Cada clave incluye hashes del ejecutable, estáticos oficiales, arrays de relieve y forzamiento y conversión/CLI, además de rejilla, configuración y timestamp. No publicar `.private`.

En el entorno histórico se usó Python 3.12 con las mismas cuatro versiones; rasterio usa GDAL 3.10.3 y pyproj usa PROJ 9.5.1. Sólo allí puede reproducirse el contraste completo con `& $python -B -u -m train.agent_a.round33.run evaluate`: necesita las etiquetas tempranas, el banco R28 validado por hash, D/P de `train/agent_a/round16/operators.py` y, para reproducir los controles adicionales, `train/shared.geo` y `train/agent_a/round22.physics` con sus dependencias. No presentar la evaluación sin el control R22 como el contraste conjunto original. La prueba unitaria D/P se omite explícitamente al faltar R16 en el clon limpio. Ver [informe](PROGRESS.md) para el alcance exacto del replay independiente y el bloqueo de R28.
