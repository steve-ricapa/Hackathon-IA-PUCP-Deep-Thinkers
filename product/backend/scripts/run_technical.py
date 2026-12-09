"""ForeFire WindDriven isolated worker. Coordinates are local Cartesian metres."""
import json
import math
import sys
import numpy as np
import pyforefire
from pyforefire import helpers


def main():
    req = json.load(sys.stdin)
    u, v = float(req["u_ms"]), float(req["v_ms"])
    model = req.get("model", "WindDriven")
    if model not in ("WindDriven", "Rothermel"):
        raise ValueError("Modelo no permitido")
    ff = pyforefire.ForeFire()
    if model == "Rothermel":
        # Fila 1 del ejemplo oficial tests/runff/fuels.csv; NO validada para Áncash.
        ff["fuelsTable"] = ("Index;Rhod;Rhol;Md;Ml;sd;sl;e;Sigmad;Sigmal;stoch;RhoA;Ta;Tau0;Deltah;DeltaH;Cp;Cpa;Ti;X0;r00;Blai;me\n"
                            "1;563.0;522.0;0.1;1.0;6099.0;7273.0;0.24;0.764;0.352;8.3;1.0;300;70000;18169000.0;18167000.0;1800;1000;600;0.3;2.5e-05;4.0;0.3\n"
                            "2;614.0;613.0;0.1;1.0;4287.0;5738.0;0.4;1.378;0.174;8.3;1.0;300;70000;18727000.0;18727000.0;1800;1000;600;0.3;2.5e-05;4.0;0.3\n"
                            "3;563.0;522.0;0.1;1.0;6099.0;7273.0;0.0;0.764;0.352;8.3;1.0;300;70000;18169000.0;18167000.0;1800;1000;600;0.3;2.5e-05;4.0;0.3")
    else:
        ff["fuelsTable"] = "Index;vv_coeff;Kcurv;beta\n1;0.1;1.0;1.0"
    ff["defaultFuelType"] = 1.
    for key, value in {"spatialIncrement": .5, "minimalPropagativeFrontDepth": 10,
                       "perimeterResolution": 10, "initialFrontDepth": .1, "relax": 1.,
                       "smoothing": 0, "minSpeed": 0., "bmapLayer": 1,
                       "windReductionFactor": 1.}.items():
        ff[key] = value
    ff["propagationModel"] = model
    ff.execute("FireDomain[sw=(0,0,0);ne=(4000,4000,0);t=0]")
    if req.get("landscape_path"):
        # loadData with one positional path loads layers into the existing domain;
        # the two-argument form instead creates another domain in version 2.6.0.
        ff.execute(f"loadData[{req['landscape_path']}]")
    else:
        fuel = np.ones((1, 1, 100, 100))
        wind_u = np.zeros((1, 2, 100, 100)); wind_u[0, 0].fill(1.)
        wind_v = np.zeros((1, 2, 100, 100)); wind_v[0, 1].fill(1.)
        ff.addLayer("propagation", model, "propagationModel")
        ff.addIndexLayer("table", "fuel", 0., 0., 0., 4000., 4000., 0., fuel)
        ff.addScalarLayer("windScalDir", "windU", 0., 0., 0., 4000., 4000., 0., wind_u)
        ff.addScalarLayer("windScalDir", "windV", 0., 0., 0., 4000., 4000., 0., wind_v)
    ff.execute("startFire[loc=(2000,2000,0.);t=0]")
    frames = []
    paths = req.get("hourly_landscapes", [])
    duration = int(req.get("duration_seconds", 360))
    step = 300 if paths else 30
    for elapsed in range(0, duration, step):
        if paths and elapsed and elapsed % 3600 == 0:
            ff.execute(f"loadData[{paths[elapsed // 3600]}]")
        if not req.get("landscape_path"):
            ff.execute(f"trigger[wind;loc=(0.,0.,0.);vel=({u},{v},0)]")
        ff.execute(f"step[dt={step}]")
        rings = []
        for path in helpers.printToPathe(ff.execute("print[]")):
            points = path.vertices.tolist()
            if len(points) < 3 or not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
                raise RuntimeError("Frente inválido o fuera del dominio")
            if paths and any(x <= 100 or x >= 3900 or y <= 100 or y >= 3900 for x, y in points):
                raise RuntimeError("El frente alcanzó el borde válido del paisaje")
            if points[0] != points[-1]:
                points.append(points[0])
            rings.append(points)
        if rings:
            frames.append({"elapsed_seconds": elapsed + step, "rings_m": rings})
        elif paths:
            raise RuntimeError("ForeFire dejó de producir perímetros")
    if not frames:
        raise RuntimeError("ForeFire no produjo perímetros utilizables")
    # Native library may log to stdout; parent reads the marked final JSON line.
    print("RESULT_JSON=" + json.dumps({"frames": frames}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
