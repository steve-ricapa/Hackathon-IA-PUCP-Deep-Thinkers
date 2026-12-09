"""Prueba sintética del ejemplo oficial WindDriven con arrays, sin datos territoriales."""
import json
import numpy as np
import pyforefire
from pyforefire import helpers

ff = pyforefire.ForeFire()
ff["fuelsTable"] = "Index;vv_coeff;Kcurv;beta\n1;1.0;1.0;1.0"
ff["defaultFuelType"] = 1.
for key, value in {"spatialIncrement": .5, "minimalPropagativeFrontDepth": 10,
                   "perimeterResolution": 10, "initialFrontDepth": .1, "relax": 1.,
                   "smoothing": 0, "minSpeed": 0., "bmapLayer": 1,
                   "windReductionFactor": 1.}.items():
    ff[key] = value
ff["propagationModel"] = "WindDriven"
ff.execute("FireDomain[sw=(0,0,0);ne=(4000,4000,0);t=0]")
fuel = np.ones((1, 1, 200, 200))
wind_u = np.zeros((1, 2, 200, 200)); wind_u[0, 0].fill(1.)
wind_v = np.zeros((1, 2, 200, 200)); wind_v[0, 1].fill(1.)
ff.addLayer("propagation", "WindDriven", "propagationModel")
ff.addIndexLayer("table", "fuel", 0., 0., 0., 4000., 4000., 0., fuel)
ff.addScalarLayer("windScalDir", "windU", 0., 0., 0., 4000., 4000., 0., wind_u)
ff.addScalarLayer("windScalDir", "windV", 0., 0., 0., 4000., 4000., 0., wind_v)
ff.execute("startFire[loc=(2000,2000,0.);t=0]")
for index in range(8):
    ff.execute(f"trigger[wind;loc=(0.,0.,0.);vel=(8,0,0);t={index * 30}]")
    ff.execute("step[dt=30]")
paths = helpers.printToPathe(ff.execute("print[]"))
vertices = [p.vertices.tolist() for p in paths if len(p.vertices) >= 3]
if not vertices:
    raise RuntimeError("ForeFire WindDriven no devolvió geometrías.")
print(json.dumps({"mode": "synthetic-array-test", "model": "WindDriven", "elapsed_simulated_seconds": 240,
                  "perimeters": vertices, "warning": "Viento y combustible sintéticos; sin T, RH ni pendiente."}))
