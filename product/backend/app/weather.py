"""Adaptador para el GFS actual y el predictor oficial ya existente en modelo.final."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import sys
import threading
import time

import numpy as np

from .config import CACHE_DIR, CODE_DIR, DATA_DIR, GP_CACHE_PATH, MODEL_DIR, MODEL_SHA256

ROOT = CODE_DIR
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_model = None
_model_key = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def model_missing() -> list[str]:
    names = ("ensemble.pt", "recencia_unet_sin.pt", "recencia_unet_tau45.pt", "recencia_unet_sin_s1000.pt", "recencia_unet_tau45_s1000.pt")
    required = [DATA_DIR / "train.npz", DATA_DIR / "static.npz", GP_CACHE_PATH,
                MODEL_DIR / "manifest.json", CACHE_DIR / "model" / "gp-manifest-v19.json"]
    required.extend(MODEL_DIR / name for name in names)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        return missing
    try:
        model_record = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        artifacts = {item["name"]: item for item in model_record["artifacts"]}
        for name in names:
            item = artifacts[name]
            if item["sha256"] != _verified_sha(MODEL_DIR / name) or item["bytes"] != (MODEL_DIR / name).stat().st_size:
                missing.append(f"{name}: no coincide con el manifiesto de descarga")
        gp = json.loads((CACHE_DIR / "model" / "gp-manifest-v19.json").read_text(encoding="utf-8"))
        for name, path in (("train", DATA_DIR / "train.npz"), ("static", DATA_DIR / "static.npz"),
                           ("gp", GP_CACHE_PATH), ("code", CODE_DIR / "modelo" / "v19.py")):
            if gp[name] != _verified_sha(path):
                missing.append(f"{name}: no coincide con la preparación GP v19")
        load_static()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        missing.append(f"Manifiesto v19 inválido: {exc}")
    return missing


def _legacy_model_missing() -> list[str]:
    required = [DATA_DIR / "train.npz", DATA_DIR / "static.npz", MODEL_DIR / "ensemble.pt"]
    required.extend(MODEL_DIR / f"{name}.pt" for name in (
        "unet_5h", "unet_7h", "unet_ancha", "unet_mixup", "unet_metrica", "unet_huber"))
    missing = [str(path) for path in required if not path.is_file()]
    if (DATA_DIR / "static.npz").is_file():
        try:
            load_static()
        except (OSError, ValueError) as exc:
            missing.append(f"static.npz inválido: {exc}")
    if not GP_CACHE_PATH.is_file():
        missing.append(str(GP_CACHE_PATH) + " (preparación GP requerida)")
    manifest = CACHE_DIR / "model" / "model-manifest.json"
    if not manifest.is_file():
        missing.append(str(manifest) + " (procedencia y hashes requeridos)")
    elif (MODEL_DIR / "ensemble.pt").is_file():
        if not MODEL_SHA256:
            missing.append("MODEL_SHA256 (configurar el hash verificado del ensemble.pt)")
        elif _verified_sha(MODEL_DIR / "ensemble.pt") != MODEL_SHA256:
            missing.append("ensemble.pt no coincide con MODEL_SHA256")
        else:
            try:
                record = json.loads(manifest.read_text(encoding="utf-8"))
                if record["artifacts"]["ensemble.pt_sha256"] != MODEL_SHA256:
                    missing.append("manifiesto local no corresponde al hash declarado de ensemble.pt")
                if GP_CACHE_PATH.is_file() and record.get("gp_cache_sha256") != _verified_sha(GP_CACHE_PATH):
                    missing.append("caché GP no coincide con el manifiesto local")
                if all(path.is_file() for path in required[:2]):
                    expected_data = record.get("created_from", {})
                    if expected_data.get("train.npz_sha256") != _verified_sha(required[0]):
                        missing.append("train.npz cambió desde la preparación del GP")
                    if expected_data.get("static.npz_sha256") != _verified_sha(required[1]):
                        missing.append("static.npz cambió desde la preparación del GP")
                expected_unets = record.get("unet_a_sha256", {})
                for path in sorted(MODEL_DIR.glob("unet_*.pt")):
                    if expected_unets.get(path.name) != _verified_sha(path):
                        missing.append(f"{path.name} no coincide con el manifiesto local")
                code_hashes = record.get("source_sha256", {})
                for relative, expected_hash in code_hashes.items():
                    source_path = CODE_DIR / relative
                    if not source_path.is_file() or _verified_sha(source_path) != expected_hash:
                        missing.append(f"código de inferencia modificado desde la preparación: {relative}")
            except (KeyError, ValueError, OSError):
                missing.append("manifiesto local inválido o incompleto")
    return missing


@lru_cache(maxsize=64)
def _sha256(path_str: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path_str, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_sha(path: Path) -> str:
    stat = path.stat()
    return _sha256(str(path), stat.st_size, stat.st_mtime_ns)


def _pipeline_signature() -> str:
    files = ("modelo/v19.py", "modelo/ensamble.py", "modelo/common.py", "datos/gfs.py")
    digests = {name: _verified_sha(CODE_DIR / name) for name in files}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def load_static() -> dict:
    path = DATA_DIR / "static.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Falta {path}; no se puede determinar cobertura geográfica.")
    with np.load(path, allow_pickle=False) as data:
        static = {key: data[key].copy() for key in data.files}
    required = {"dem", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"}
    absent = sorted(required - static.keys())
    if absent:
        raise ValueError(f"static.npz incompleto; faltan {absent}.")
    expected_shapes = {"gfs_lats": (17,), "gfs_lons": (13,), "wrf_lats": (70,), "wrf_lons": (35,), "dem": (70, 35)}
    for name, shape in expected_shapes.items():
        if static[name].shape != shape or not np.isfinite(static[name]).all():
            raise ValueError(f"static.npz: {name} debe tener shape {shape} y valores finitos.")
    if not (np.all(np.diff(static["gfs_lats"]) < 0) and np.all(np.diff(static["gfs_lons"]) > 0)
            and np.all(np.diff(static["wrf_lats"]) > 0) and np.all(np.diff(static["wrf_lons"]) > 0)):
        raise ValueError("static.npz tiene orientación de ejes inesperada (GFS norte→sur; WRF sur→norte; longitudes oeste→este).")
    return static


def domain() -> dict:
    st = load_static()
    return {
        "crs": "EPSG:4326",
        "weather_grid": {"rows": 17, "cols": 13, "spacing_degrees": 0.25},
        "model_grid": {"rows": int(len(st["wrf_lats"])), "cols": int(len(st["wrf_lons"]))},
        "bounds": {
            "south": float(st["wrf_lats"].min()), "north": float(st["wrf_lats"].max()),
            "west": float(st["wrf_lons"].min()), "east": float(st["wrf_lons"].max()),
        },
        "coordinates": "lat/lon; filas de static.npz en su orden oficial (sur→norte)",
        "terrain": "DEM oficial de static.npz; no es mapa de combustible",
    }


def _cache_key(hours: int, times=None, input_sha256: str = "") -> str:
    from datos.gfs import LATS, LONS
    manifest = CACHE_DIR / "model" / "gp-manifest-v19.json"
    checkpoints = MODEL_DIR / 'manifest.json'
    manifest_sha = _verified_sha(manifest) if manifest.is_file() else "unavailable"
    params = {"source": "open-meteo", "model": "gfs_global", "hours": hours, "past_hours": 48,
              "coordinates": [LATS.tolist(), LONS.tolist()], "windows": [-24, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12, 24],
              "preprocess": "gfs.py:RHU-V-v2", "model_code": "v19-8caa2fa",
              "checkpoints_manifest_sha256": _verified_sha(checkpoints) if checkpoints.is_file() else 'unavailable', "inference_manifest_sha256": manifest_sha,
              "times": [str(t) for t in times] if times is not None else [], "input_sha256": input_sha256,
              "preprocess_sha256": _verified_sha(CODE_DIR / "datos" / "gfs.py"),
              "ensemble_code_sha256": _verified_sha(CODE_DIR / "modelo" / "ensamble.py"), "pipeline_sha256": _pipeline_signature()}
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def _cache_metadata(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return json.loads(str(archive["metadata"].item()))
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def latest_matching_cache(forecast_hours: int | None = None) -> tuple[Path, dict] | None:
    if model_missing():
        return None
    gp_sha = _verified_sha(CACHE_DIR / "model" / "gp-manifest-v19.json")
    model_sha = _verified_sha(MODEL_DIR / "manifest.json")
    directory = CACHE_DIR / "weather"
    if directory.exists():
        for path in sorted(directory.glob("*.npz"), key=lambda item: item.stat().st_mtime, reverse=True):
            metadata = _cache_metadata(path)
            if metadata and forecast_hours is not None and metadata.get('forecast_hours') != forecast_hours:
                continue
            if metadata and metadata.get("model") == "v19-8caa2fa" and metadata.get("gp_manifest_sha256") == gp_sha and metadata.get("checkpoints_manifest_sha256") == model_sha and metadata.get("pipeline_sha256") == _pipeline_signature():
                return path, metadata
    return None


def _legacy_latest_matching_cache() -> tuple[Path, dict] | None:
    manifest = CACHE_DIR / "model" / "model-manifest.json"
    if not MODEL_SHA256 or not manifest.is_file():
        return None
    manifest_sha = _verified_sha(manifest)
    directory = CACHE_DIR / "weather"
    if not directory.exists():
        return None
    for path in sorted(directory.glob("*.npz"), key=lambda item: item.stat().st_mtime, reverse=True):
        metadata = _cache_metadata(path)
        if metadata and metadata.get("ensemble_sha256") == MODEL_SHA256 and metadata.get("model_manifest_sha256") == manifest_sha:
            return path, metadata
    return None


def _fetch_and_predict(hours: int = 24) -> dict:
    """Ejecuta solo el modelo de entrega. No hay sustituto silencioso si faltan artefactos."""
    from datos.gfs import get_gfs_forecast

    missing = model_missing()
    if missing:
        raise RuntimeError("Inferencia no disponible: " + "; ".join(missing))

    current_hour = datetime.now(timezone.utc).strftime('%Y%m%d%H')
    previous = latest_matching_cache()
    if previous is not None:
        path, metadata = previous
        if metadata.get('forecast_hours') == hours and time.time() - path.stat().st_mtime < 3600:
            with np.load(path, allow_pickle=False) as d:
                cached_times = d['times']
                index = int(np.searchsorted(cached_times, current_hour))
                if index >= 24 and len(cached_times) >= index + hours + 24 and cached_times[index] == current_hour:
                    return {"X": d["X"].copy(), "times": cached_times, "prediction": d["prediction"].copy(),
                            "metadata": {**metadata, 'forecast_start_index': index,
                                         'forecast_start_utc_hour': current_hour}, "cached": True}

    X, times = get_gfs_forecast(forecast_hours=hours + 48, past_hours=48)
    downloaded_at = datetime.now(timezone.utc).isoformat()
    if len(times) < 4 or X.shape != (len(times), 17, 13, 4) or not np.isfinite(X).all():
        raise RuntimeError("Open-Meteo devolvió un campo GFS incompleto o incompatible.")
    timestamps = np.asarray([datetime.strptime(str(t), '%Y%m%d%H') for t in times], dtype='datetime64[h]')
    if not np.all(np.diff(timestamps) == np.timedelta64(1, 'h')):
        raise RuntimeError('El contexto horario de Open-Meteo tiene vacíos o duplicados.')
    from datos.gfs import LATS, LONS
    axes = load_static()
    if not (np.allclose(axes['gfs_lats'], LATS, atol=1e-6, rtol=0) and np.allclose(axes['gfs_lons'], LONS, atol=1e-6, rtol=0)):
        raise RuntimeError('Las coordenadas GFS no corresponden a la grilla oficial de v19.')
    forecast_start = next((i for i, t in enumerate(times) if str(t) >= current_hour), None)
    if forecast_start is None or forecast_start < 24 or len(times) < forecast_start + hours + 24:
        raise RuntimeError('El pronóstico no cubre el horizonte solicitado y su contexto de ±24 horas.')
    input_sha = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
    key = _cache_key(hours, times, input_sha)
    cache = CACHE_DIR / "weather" / f"{key}.npz"
    manifest_path = CACHE_DIR / "model" / "gp-manifest-v19.json"
    manifest_sha = _verified_sha(manifest_path) if manifest_path.is_file() else ""
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        metadata = _cache_metadata(cache)
        if metadata and metadata.get("model") == "v19-8caa2fa" and metadata.get("gp_manifest_sha256") == manifest_sha and metadata.get("checkpoints_manifest_sha256") == _verified_sha(MODEL_DIR / "manifest.json") and metadata.get("pipeline_sha256") == _pipeline_signature():
            with np.load(cache, allow_pickle=False) as d:
                return {"X": d["X"].copy(), "times": d["times"].copy(), "prediction": d["prediction"].copy(),
                        "metadata": metadata, "cached": True}

    # GP prepared explicitly; never fitted during a request.
    with _model_lock:
        global _model, _model_key
        device = os.environ.get('FORECAST_DEVICE', 'cpu')
        if device not in ('cpu', 'cuda'):
            raise RuntimeError('FORECAST_DEVICE debe ser cpu o cuda.')
        model_key = (manifest_sha, _verified_sha(MODEL_DIR / "manifest.json"), device)
        if _model is None or _model_key != model_key:
            from modelo.v19 import ModeloFinal
            _model = ModeloFinal(data=DATA_DIR, models=MODEL_DIR, dev=device, gp_cache=GP_CACHE_PATH)
            _model_key = model_key
    started = time.perf_counter()
    prediction = _model.predecir(X, times)
    latency = time.perf_counter() - started
    if (prediction.shape != (len(times), 70, 35, 4) or not np.isfinite(prediction).all()
            or np.any((prediction[..., 0] < 0) | (prediction[..., 0] > 100)) or np.any(prediction[..., 1] <= 0)):
        raise RuntimeError(f"Salida del modelo no válida: {prediction.shape}.")
    metadata = {
        "source": "Open-Meteo GFS global", "downloaded_at": downloaded_at,
        "valid_from": str(times[0]), "valid_to": str(times[-1]), "channels": ["RH", "T", "U", "V"],
        "forecast_start_index": forecast_start, "forecast_start_utc_hour": current_hour, "forecast_hours": hours,
        "units": ["%", "K", "m/s", "m/s"], "gfs_shape": list(X.shape),
        "prediction_shape": list(prediction.shape), "latency_seconds": latency,
        "model_run_time": None, "model_run_note": "El endpoint usado no expuso el ciclo de emisión en el contrato registrado.",
        "gp_manifest_sha256": manifest_sha,
        "checkpoints_manifest_sha256": _verified_sha(MODEL_DIR / "manifest.json"),
        "model": "v19-8caa2fa", "inference_device": device,
        "input_sha256": input_sha,
        "pipeline_sha256": _pipeline_signature(),
        "spatial_resolution": "GFS ~27 km; salida del modelo ~3 km; sin super-resolución adicional",
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temp, X=X, times=times, prediction=prediction,
                        metadata=np.asarray(json.dumps(metadata)))
    os.replace(temp, cache)
    return {"X": X, "times": times, "prediction": prediction, "metadata": metadata, "cached": False}


def fetch_and_predict(hours: int = 24) -> dict:
    # Evita dos refresh simultáneos pisando el mismo temporal o cargando el ensemble a la vez.
    with _inference_lock:
        return _fetch_and_predict(hours)
