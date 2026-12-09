from datetime import datetime, timezone, timedelta
import time
import json
import importlib.util
import hashlib
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import APP_ENV, FIRMS_MAP_KEY, CACHE_DIR
from .fields import select_weather_field, vapor_pressure_deficit
from .firms import hotspots_for_domain
from .gfs_point import get_gfs_point
from .gfs_grid import fetch_grid, load_grid
from .landscape import build_fields, write_landscape
from .territory import pilot_fields, cached_tile
from .projection import CRS, origin
from .spatial_metrics import perimeter_geometry, perimeter_metrics, arrival_bands
from .schemas import Readiness, SimulationRequest
from .simulations import get_simulation, list_simulations, save_simulation
from .weather import domain, fetch_and_predict, latest_matching_cache, load_static, model_missing, _verified_sha

app = FastAPI(title="Simulador de incendios forestales", version="1.0.0",
              description="Herramienta experimental; no es un sistema operativo de emergencia.")
if APP_ENV == "development":
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                       allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/v1/readiness", response_model=Readiness)
def readiness():
    missing = model_missing()
    engine_available = importlib.util.find_spec("pyforefire") is not None
    return Readiness(ready=not missing and engine_available, model_available=not missing,
                     engine_available=engine_available, missing=missing,
                     engine="ForeFire 2.6.0: Rothermel experimental con viento espacial por hora; WindDriven diagnóstico" if engine_available else "ForeFire no instalado",
                     warning="Escenarios experimentales; no usar para evacuación ni combate.")


@app.get("/api/v1/domain")
def get_domain():
    try:
        return domain()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/v1/landscape/metadata")
def landscape_metadata():
    try:
        info = domain()
        return {"source": "data/static.npz oficial montado localmente", "dem_available": True,
                "dem_shape": [info["model_grid"]["rows"], info["model_grid"]["cols"]],
                "resolution_km_approx": 3, "bounds": info["bounds"],
                "vertical_datum": "no declarado en el contrato del archivo; no se presenta como elevación geodésica certificada",
                "fuel_map": False, "license": "Datos sujetos a las reglas de redistribución de la competencia; no se incluyen en el repositorio."}
    except (FileNotFoundError, ValueError) as exc:
        return {"source": None, "dem_available": False, "fuel_map": False, "message": str(exc)}


@app.get("/api/v1/landscape/terrain")
def landscape_terrain():
    import numpy as np
    try:
        st = load_static()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc
    dem = np.asarray(st["dem"], dtype=np.float32)
    if dem.shape != (len(st["wrf_lats"]), len(st["wrf_lons"])) or not np.isfinite(dem).all():
        raise HTTPException(503, "DEM estático incompatible o no finito.")
    return {"latitudes": st["wrf_lats"].tolist(), "longitudes": st["wrf_lons"].tolist(),
            "elevation_m": dem.tolist(), "resolution_km_approx": 3,
            "source": "data/static.npz (DEM oficial del dominio)"}


@app.get('/api/v1/terrain/layer.json')
def local_terrain_metadata():
    path = CACHE_DIR / 'terrain-tiles' / 'layer.json'
    if not path.is_file() or not path.with_name('vertical-provenance.json').is_file():
        raise HTTPException(404, 'No hay terrain tiles locales preparados con datum documentado.')
    return FileResponse(path, media_type='application/json', headers={'Cache-Control': 'no-cache'})


@app.get('/api/v1/terrain/{level}/{x}/{y}.terrain')
def local_terrain_tile(level: int, x: int, y: int):
    if not (0 <= level <= 20 and 0 <= x < 2 ** (level + 1) and 0 <= y < 2 ** level):
        raise HTTPException(404, 'Tile fuera de rango.')
    path = CACHE_DIR / 'terrain-tiles' / str(level) / str(x) / f'{y}.terrain'
    if not path.is_file():
        raise HTTPException(404, 'Tile no disponible.')
    with path.open('rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    headers = {'Cache-Control': 'public, max-age=3600'}
    if compressed:
        headers['Content-Encoding'] = 'gzip'
    return FileResponse(path, media_type='application/octet-stream', headers=headers)


@app.get("/api/v1/weather/metadata")
def weather_metadata(hours: int | None = None):
    match = latest_matching_cache(hours)
    if match is None:
        return {"available": False, "message": "Aún no se ha solicitado meteorología."}
    path, metadata = match
    return {"available": True, "cached": True, "cache_age_seconds": max(0, time.time() - path.stat().st_mtime), **metadata}


def scenario_forecast(mode):
    if mode == 'live':
        return fetch_and_predict(24)
    import numpy as np
    match = latest_matching_cache(24)
    if match is None:
        raise HTTPException(409, 'No hay pronóstico de demostración local. Ejecuta primero una simulación con IA actual.')
    path, metadata = match
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in ('X', 'prediction', 'times')}
        times = data['times']
        start = int(metadata['forecast_start_index'])
        if not 0 <= start <= len(times) - 24 or str(times[start]) != metadata['forecast_start_utc_hour']:
            raise ValueError('horizonte incompatible')
        for name, shape in (('X', (17, 13, 4)), ('prediction', (70, 35, 4))):
            if data[name].shape != (len(times), *shape) or not np.isfinite(data[name]).all():
                raise ValueError('grilla inválida')
        if hashlib.sha256(np.ascontiguousarray(data['X']).tobytes()).hexdigest() != metadata['input_sha256']:
            raise ValueError('hash de GFS incompatible')
        return {**data, 'metadata': {**metadata, 'weather_mode': 'demo'}, 'cached': True}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, 'Pronóstico de demostración inválido. Genera un nuevo lote en modo actual.') from exc


@app.get("/api/v1/weather/gfs-point")
def gfs_point(latitude: float = Query(ge=-90, le=90), longitude: float = Query(ge=-180, le=180),
              hours: int = Query(default=24, ge=1, le=72)):
    try:
        bounds = domain()["bounds"]
        if not (bounds["south"] <= latitude <= bounds["north"] and bounds["west"] <= longitude <= bounds["east"]):
            raise HTTPException(422, "Ubicación fuera del dominio de estudio.")
        return get_gfs_point(latitude, longitude, hours)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "No se pudo obtener GFS puntual desde Open-Meteo.") from exc


# The local deployment runs one backend process. Reject extra work rather than queue it.
_heavy_operation = threading.Lock()


def run_exclusively(action, *args):
    if not _heavy_operation.acquire(blocking=False):
        raise HTTPException(409, "Ya hay una operación en curso. Espera a que termine antes de intentar otra.")
    try:
        return action(*args)
    finally:
        _heavy_operation.release()


@app.post("/api/v1/weather/refresh")
def refresh_weather(hours: int = Query(default=24, ge=6, le=72)):
    return run_exclusively(_refresh_weather, hours)


def _refresh_weather(hours: int):
    try:
        result = fetch_and_predict(hours)
        return {"metadata": result["metadata"], "cached": result["cached"]}
    except Exception as exc:
        # El detalle de recursos faltantes es útil; no se devuelve stack trace.
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/v1/weather/gfs-grid/refresh")
def refresh_gfs_grid():
    return run_exclusively(_refresh_gfs_grid)


def _refresh_gfs_grid():
    try:
        grid = fetch_grid(24)
        return {"metadata": grid["metadata"], "valid_from": str(grid["times"][0]),
                "valid_to": str(grid["times"][-1]), "shape": list(grid["X"].shape)}
    except Exception as exc:
        raise HTTPException(503, "No se pudo obtener la grilla GFS de Open-Meteo.") from exc


@app.get("/api/v1/weather/gfs-grid/field")
def gfs_grid_field(variable: str = Query(pattern="^(RH|T|U|V|VPD|wind_speed)$"), time_index: int = Query(default=0, ge=0)):
    import numpy as np
    from datos.gfs import LATS, LONS
    try:
        grid = load_grid(24)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Primero actualice la grilla GFS.") from exc
    if time_index >= len(grid["times"]):
        raise HTTPException(422, "Hora fuera del pronóstico disponible.")
    # Intercambio para Cesium en orden sur→norte: se invierten filas, no componentes U/V.
    prediction = grid["X"][time_index, ::-1]
    if variable == "VPD":
        try:
            values = vapor_pressure_deficit(prediction)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        bearing = None
        unit = "kPa"
    elif variable == "wind_speed":
        u, v = prediction[..., 2], prediction[..., 3]
        values = np.hypot(u, v)
        bearing = (np.degrees(np.arctan2(u, v)) + 360) % 360
        bearing[values < .1] = -1
        unit = "m/s"
    else:
        channel = {"RH": 0, "T": 1, "U": 2, "V": 3}[variable]
        values = prediction[..., channel] - 273.15 if variable == "T" else prediction[..., channel]
        bearing = None
        unit = {"RH": "%", "T": "°C", "U": "m/s", "V": "m/s"}[variable]
    return {"variable": variable, "unit": unit, "time": str(grid["times"][time_index]),
            "resolution_km": 27, "latitudes": LATS[::-1].tolist(), "longitudes": LONS.tolist(),
             "values": values.tolist(), "elevation_m": np.full(values.shape, 6500).tolist(),
             "wind_u": prediction[..., 2].tolist() if variable == "wind_speed" else None,
             "wind_v": prediction[..., 3].tolist() if variable == "wind_speed" else None,
            "direction_to_deg": bearing.tolist() if bearing is not None else None,
            "metadata": {**grid["metadata"], "display_altitude_note": "altura de representación fija, no elevación"}}


@app.get("/api/v1/weather/field")
def weather_field(variable: str = Query(pattern="^(RH|T|U|V|VPD|wind_speed)$"), time_index: int = Query(default=0, ge=0)):
    import numpy as np
    match = latest_matching_cache()
    if match is None:
        raise HTTPException(404, "No hay campos meteorológicos calculados.")
    path, cache_metadata = match
    with np.load(path, allow_pickle=False) as d:
        if time_index >= len(d['times']):
            raise HTTPException(422, 'Hora fuera del pronóstico disponible.')
        idx = time_index
        prediction = d["prediction"][idx]
        try:
            field, unit, direction_to = select_weather_field(prediction, variable)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        st = load_static()
        return {"variable": variable, "unit": unit,
                "time": str(d["times"][idx]), "resolution_km": 3,
                "latitudes": st["wrf_lats"].tolist(), "longitudes": st["wrf_lons"].tolist(),
                 "values": field.tolist(), "elevation_m": st["dem"].tolist(),
                 "wind_u": prediction[..., 2].tolist() if variable == "wind_speed" else None,
                 "wind_v": prediction[..., 3].tolist() if variable == "wind_speed" else None,
                "direction_to_deg": direction_to.tolist() if direction_to is not None else None,
                "metadata": {**cache_metadata, "cache_age_seconds": max(0, time.time() - path.stat().st_mtime)}}


@app.post("/api/v1/simulations")
def create_simulation(request: SimulationRequest):
    return run_exclusively(_create_simulation, request)


def _create_simulation(request: SimulationRequest, weather_override: dict | None = None):
    if request.ignition_time is not None:
        raise HTTPException(422, "La selección de hora de inicio aún no está implementada.")
    try:
        b = domain()["bounds"]
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc
    if not (b["south"] <= request.latitude <= b["north"] and b["west"] <= request.longitude <= b["east"]):
        raise HTTPException(422, "La ubicación está fuera del dominio meteorológico real de la IA.")
    gfs = None
    terrain_fields = None
    territory = None
    static = load_static()
    if request.source in ("gfs_27km", "ai_3km"):
        try:
            if weather_override is not None:
                gfs = weather_override
            elif request.source == 'gfs_27km' and request.weather_mode == 'live':
                gfs = fetch_grid(24)
            else:
                predicted = scenario_forecast(request.weather_mode)
                start = predicted['metadata']['forecast_start_index']
                hours = slice(start, start + 24)
                fine = request.source == 'ai_3km'
                label = 'Modelo v19 con GFS Open-Meteo' if fine else 'GFS Open-Meteo'
                gfs = {'X': predicted['prediction' if fine else 'X'][hours], 'times': predicted['times'][hours],
                       'metadata': {**predicted['metadata'], 'source': ('Demo local · ' if request.weather_mode == 'demo' else '') + label}}
            times = [datetime.strptime(str(t), "%Y%m%d%H") for t in gfs["times"]]
            if len(times) < request.duration_hours or any(b - a != timedelta(hours=1) for a, b in zip(times, times[1:])):
                raise ValueError("El horizonte solicitado excede el pronóstico horario disponible o contiene vacíos.")
            terrain_fields = build_fields(request.latitude, request.longitude, static, gfs["X"][0])
            territory = pilot_fields(terrain_fields["latitudes"], terrain_fields["longitudes"], terrain_fields["origin_utm"], terrain_fields["resolution_m"])
            if territory is not None:
                if request.model != "Rothermel":
                    raise ValueError("El piloto territorial admite únicamente Rothermel: WindDriven no tiene barrera no combustible verificada.")
                terrain_fields["altitude"] = territory["copernicus"]
                terrain_fields["fuel"] = territory["fuel"]
                if terrain_fields["fuel"][10, 10] == 3:
                    raise ValueError("El punto inicial cae en una clase WorldCover no combustible; seleccione otra ubicación.")
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, f"No se pudo preparar el escenario con la fuente elegida: {exc}") from exc
    u = float(terrain_fields["windU"].mean()) if terrain_fields else 4.
    v = float(terrain_fields["windV"].mean()) if terrain_fields else 0.
    worker = Path(__file__).resolve().parents[1] / "scripts" / "run_technical.py"
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="forefire-") as folder:
            landscape_path = None
            hourly_landscapes = []
            weather_hours = []
            if terrain_fields is not None:
                for i in range(request.duration_hours):
                    fields = terrain_fields if i == 0 else build_fields(request.latitude, request.longitude, static, gfs["X"][i])
                    if territory is not None:
                        fields["altitude"], fields["fuel"] = territory["copernicus"], territory["fuel"]
                    path = str(Path(folder) / f"landscape-{i}.nc")
                    write_landscape(path, fields, str(gfs["times"][i]))
                    hourly_landscapes.append(path)
                    weather_hours.append({"time": str(gfs["times"][i]), "u_mean_ms": float(fields["windU"].mean()), "v_mean_ms": float(fields["windV"].mean())})
                landscape_path = hourly_landscapes[0]
            proc = subprocess.run([sys.executable, str(worker)], input=json.dumps({"u_ms": u, "v_ms": v, "model": request.model,
                                  "landscape_path": landscape_path, "hourly_landscapes": hourly_landscapes,
                                  "duration_seconds": request.duration_hours * 3600 if gfs else 360}), capture_output=True, text=True, timeout=180, check=True)
        line = next(x for x in proc.stdout.splitlines() if x.startswith("RESULT_JSON="))
        result = json.loads(line.removeprefix("RESULT_JSON="))
    except (subprocess.SubprocessError, StopIteration, ValueError) as exc:
        raise HTTPException(503, "El motor ForeFire falló o excedió el tiempo máximo.") from exc
    lat, lon = request.latitude, request.longitude
    import numpy as np
    frames = []
    try:
        utm_origin = origin(lat, lon)
        for frame in result["frames"]:
            geometry, area = perimeter_geometry(frame['rings_m'], lat, lon)
            frames.append({'elapsed_seconds': frame['elapsed_seconds'], 'enclosed_area_m2': area, 'geometry': geometry})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    terrain_hash = None
    if terrain_fields is not None:
        h = hashlib.sha256()
        for name in ("altitude", "fuel"):
            arr = np.ascontiguousarray(terrain_fields[name])
            h.update(str(arr.dtype).encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
        terrain_hash = h.hexdigest()
    territory_sources = ({name: _verified_sha(cached_tile(name)) for name in ('worldcover', 'copernicus')}
                         if territory is not None else {})
    output = {"mode": ("ai_v19_experimental" if request.source == "ai_3km" else "gfs_experimental") if gfs else "technical_synthetic", "engine": f"ForeFire 2.6.0 {request.model}", "frames": frames,
            "created_at": datetime.now(timezone.utc).isoformat(), "duration_compute_seconds": time.perf_counter() - started,
            "configuration": {"latitude": lat, "longitude": lon, "duration_seconds": request.duration_hours * 3600 if gfs else 360, "fuel": "WorldCover 2021 a filas ForeFire 1/2/3, supuesto no calibrado" if territory is not None else "fila 1 oficial" if request.model == "Rothermel" else "vv_coeff=0.1", "terrain": "Copernicus DEM GLO-30 (DSM)" if territory is not None else "DEM oficial ~3 km interpolado" if gfs else "flat", "simulation_grid_m": 200 if gfs else None, "projection": CRS, "terrain_fuel_sha256": terrain_hash, "territory_sources_sha256": territory_sources},
            "weather": {"source": gfs["metadata"]["source"], "time": str(gfs["times"][0]), "times_used": [str(t) for t in gfs["times"][:request.duration_hours]], "hourly": weather_hours, "u_mean_ms": u, "v_mean_ms": v, "resolution_km_approx": 3 if request.source == "ai_3km" else 27} if gfs else {"source": "sintética", "u_ms": u, "v_ms": v},
            "assumptions": ("Escenario experimental: " + (("viento " + ("v19 ~3 km" if request.source == "ai_3km" else "GFS ~27 km") + " espacial constante por hora, recargado sin reiniciar el frente; ") if gfs else "viento uniforme constante y terreno plano; ") +
                            ("Copernicus DSM 30 m y WorldCover 2021 10 m remuestreados a 200 m; combustible de referencia supuesto, no calibrado para Áncash" if territory is not None else "DEM oficial ~3 km y combustible uniforme supuesto, no calibrado para Áncash" if gfs else "combustible uniforme vv_coeff=0.1 sin calibrar") +
                            "; T y RH no intervienen. Proyección local UTM 18S. No es pronóstico ni escenario operacional."),
             "area_note": "Área encerrada por perímetros; no necesariamente superficie quemada."}
    output['configuration'].update({'origin_utm_m': utm_origin, 'ignition_local_m': [2000, 2000], 'domain_m': [4000, 4000],
                                    'snapshot_seconds': 300 if gfs else 30, 'worker_sha256': _verified_worker_sha()})
    if gfs:
        output['weather']['provenance'] = gfs['metadata']
        # Private replay data: only the actual forecast fields used, never train/static archives.
        from datos.gfs import LATS, LONS
        fine = request.source == 'ai_3km'
        output['weather']['archive'] = {
            'latitudes': (static['wrf_lats'] if fine else LATS).tolist(),
            'longitudes': (static['wrf_lons'] if fine else LONS).tolist(),
            'channels': ['RH', 'T', 'U', 'V'], 'units': ['%', 'K', 'm/s', 'm/s'],
            'values': gfs['X'][:request.duration_hours].tolist(),
        }
    output["id"] = save_simulation(output)
    return output


@app.post("/api/v1/comparisons/gfs-v19")
def compare_gfs_v19(request: SimulationRequest):
    """One frozen GFS input, one inference, equal physics/timestamps; no quality claim."""
    return run_exclusively(_compare_gfs_v19, request)


def _compare_gfs_v19(request: SimulationRequest):
    try:
        prediction = scenario_forecast(request.weather_mode)
        start = prediction['metadata']['forecast_start_index']
        ix = slice(start, start + 24)
        times = prediction['times'][ix]
        label = 'Demo local · ' if request.weather_mode == 'demo' else ''
        base = {'X': prediction['X'][ix], 'times': times, 'metadata': {'source': label + 'GFS usado como entrada de v19', 'input_sha256': prediction['metadata']['input_sha256']}}
        ai = {'X': prediction['prediction'][ix], 'times': times, 'metadata': {**prediction['metadata'], 'source': label + 'Modelo v19 con el mismo GFS'}}
        a = _create_simulation(request.model_copy(update={"source": "gfs_27km"}), base)
        b = _create_simulation(request.model_copy(update={"source": "ai_3km"}), ai)
        if a['engine'] != b['engine'] or a["configuration"] != b["configuration"] or a["weather"]["times_used"] != b["weather"]["times_used"]:
            raise ValueError("Las condiciones físicas o temporales difieren; comparación rechazada.")
        common = {"configuration": a["configuration"], "times": a["weather"]["times_used"],
                  "engine": a["engine"], "worker": _verified_worker_sha(), "snapshot_seconds": 300}
        signature = hashlib.sha256(json.dumps(common, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        # Evaluate both sources on the same model-grid points. This is not a skill score.
        import numpy as np
        from scipy.interpolate import RegularGridInterpolator
        from datos.gfs import LATS, LONS
        st = load_static()
        lat, lon = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
        points = np.stack((lat, lon), axis=-1)
        deltas = []
        for i in range(request.duration_hours):
            coarse = RegularGridInterpolator((LATS[::-1], LONS), base["X"][i, ::-1], bounds_error=True)(points)
            fine = ai["X"][i]
            difference = np.mean(fine - coarse, axis=(0, 1))
            delta_vpd = np.mean(vapor_pressure_deficit(fine) - vapor_pressure_deficit(coarse))
            deltas.append({"time": str(base["times"][i]), "delta_rh_percent_points": float(difference[0]),
                           "delta_t_c": float(difference[1]), "delta_u_ms": float(difference[2]),
                           "delta_v_ms": float(difference[3]), "delta_vpd_kpa": float(delta_vpd)})
        frames_b = {frame['elapsed_seconds']: frame for frame in b['frames']}
        if [f['elapsed_seconds'] for f in a['frames']] != [f['elapsed_seconds'] for f in b['frames']]:
            raise ValueError('Snapshots temporales incompatibles; comparación rechazada.')
        intersections = []
        for frame in a['frames']:
            other = frames_b.get(frame['elapsed_seconds'])
            if other is None:
                raise ValueError('Snapshots temporales incompatibles; comparación rechazada.')
            intersections.append({'elapsed_seconds': frame['elapsed_seconds'],
                                  **perimeter_metrics(frame['geometry'], other['geometry'])})
        comparison = {"signature": signature, "configuration": common, "gfs": a, "ai": b,
                "weather_differences": deltas, "intersections": intersections,
                "note": "Diferencias de escenario, no evidencia de precisión o superioridad."}
        from .replay import save_replay
        return {**comparison, 'replay_id': save_replay(comparison)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


def _verified_worker_sha():
    return hashlib.sha256((Path(__file__).resolve().parents[1] / "scripts" / "run_technical.py").read_bytes()).hexdigest()


@app.get("/api/v1/simulations")
def simulations():
    return list_simulations()


@app.get("/api/v1/simulations/{simulation_id}")
def simulation(simulation_id: str):
    try:
        return get_simulation(simulation_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Simulación no encontrada.")


@app.get('/api/v1/simulations/{simulation_id}/arrival')
def scenario_arrival(simulation_id: str):
    scenario = simulation(simulation_id)
    try:
        return arrival_bands(scenario['frames'])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get('/api/v1/replays/{replay_id}')
def read_replay(replay_id: str):
    from .replay import replay_path
    try:
        return FileResponse(replay_path(replay_id), media_type='application/json', headers={'Cache-Control': 'no-store'})
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, 'Reproducción no disponible o inválida.') from exc


@app.get('/api/v1/replays/{replay_id}/arrival')
def replay_arrival(replay_id: str):
    from .replay import replay_path
    try:
        record = json.loads(replay_path(replay_id).read_bytes())
        return arrival_bands(record['comparison']['gfs']['frames'])
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(404, 'Tiempo de llegada de la reproducción no disponible.') from exc


@app.get('/api/v1/simulations/{simulation_id}/exposure')
def scenario_exposure(simulation_id: str, elapsed_seconds: int = Query(ge=0)):
    from .exposure import exposure
    scenario = simulation(simulation_id)
    frame = next((item for item in scenario['frames'] if item['elapsed_seconds'] == elapsed_seconds), None)
    if frame is None:
        raise HTTPException(404, 'Snapshot no disponible.')
    try:
        return exposure(frame['geometry'])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, 'La capa territorial local no cumple su contrato.') from exc


@app.get('/api/v1/hotspots/status')
def hotspots_status():
    return {'configured': bool(FIRMS_MAP_KEY.strip())}


@app.get("/api/v1/hotspots")
def hotspots():
    return hotspots_for_domain(FIRMS_MAP_KEY, get_domain()['bounds'])
