"""Ejemplo oficial aislado: prueba de instalación, no predicción de incendio."""
import json
import pyforefire as forefire
from pyforefire import helpers

ff = forefire.ForeFire()
ff.execute("FireDomain[sw=(0,0,0);ne=(10000,10000,0);t=0]")
ff.addLayer("propagation", "Iso", "propagationModel")
ff.execute("startFire[loc=(5000,5000,0.0)]")
ff.execute("step[dt=1000]")
result = ff.execute("print[]")
paths = helpers.printToPathe(result)
vertices = [p.vertices.tolist() for p in paths if len(p.vertices) >= 3]
if not vertices:
    raise RuntimeError("ForeFire no devolvió geometrías para el ejemplo oficial.")
print(json.dumps({"mode": "synthetic-installation-test", "model": "Iso", "elapsed_simulated_seconds": 1000,
                  "perimeters": vertices, "warning": "Prueba sintética isotrópica; no usa meteorología ni representa pronóstico."}))
