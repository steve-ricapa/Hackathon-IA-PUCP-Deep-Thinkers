"""Prueba sintética, no calibrada, con fila 1 de tests/runff/fuels.csv oficial.

https://github.com/forefireAPI/forefire/blob/master/tests/runff/fuels.csv
No prueba DEM real ni identificación de combustible andino.
"""
import numpy as np
import pyforefire
from pyforefire import helpers

ff = pyforefire.ForeFire()
ff["fuelsTable"] = (
    "Index;Rhod;Rhol;Md;Ml;sd;sl;e;Sigmad;Sigmal;stoch;RhoA;Ta;Tau0;Deltah;DeltaH;Cp;Cpa;Ti;X0;r00;Blai;me\n"
    "1;563.0;522.0;0.1;1.0;6099.0;7273.0;0.24;0.764;0.352;8.3;1.0;300;70000;18169000.0;18167000.0;1800;1000;600;0.3;2.5e-05;4.0;0.3"
)
ff["defaultFuelType"] = 1.
for key, value in {"spatialIncrement": .5, "minimalPropagativeFrontDepth": 10,
                   "perimeterResolution": 10, "initialFrontDepth": .1, "relax": 1.,
                   "smoothing": 0, "minSpeed": 0., "bmapLayer": 1,
                   "windReductionFactor": 1.}.items():
    ff[key] = value
ff["propagationModel"] = "Rothermel"
ff.execute("FireDomain[sw=(0,0,0);ne=(4000,4000,0);t=0]")
fuel = np.ones((1, 1, 100, 100))
wind_u = np.zeros((1, 2, 100, 100)); wind_u[0, 0].fill(1.)
wind_v = np.zeros((1, 2, 100, 100)); wind_v[0, 1].fill(1.)
ff.addLayer("propagation", "Rothermel", "propagationModel")
ff.addIndexLayer("table", "fuel", 0., 0., 0., 4000., 4000., 0., fuel)
ff.addScalarLayer("windScalDir", "windU", 0., 0., 0., 4000., 4000., 0., wind_u)
ff.addScalarLayer("windScalDir", "windV", 0., 0., 0., 4000., 4000., 0., wind_v)
ff.execute("startFire[loc=(2000,2000,0.);t=0]")
ff.execute("trigger[wind;loc=(0.,0.,0.);vel=(4,0,0);t=0]")
ff.execute("step[dt=120]")
paths = helpers.printToPathe(ff.execute("print[]"))
points = [p.vertices for p in paths if len(p.vertices) >= 3]
if not points:
    raise RuntimeError("Rothermel no devolvió perímetros")
print("ROTHERMEL_SYNTHETIC_OK", len(points), sum(len(p) for p in points))
