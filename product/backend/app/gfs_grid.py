"""Pronóstico GFS en grilla oficial, independiente de pesos de IA."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np

from .config import CACHE_DIR
from datos.gfs import LATS, LONS, get_gfs_forecast

_lock = threading.Lock()


def _path(hours: int) -> Path:
    key = {"source": "open-meteo:gfs_global", "forecast_hours": hours, "past_hours": 0,
           "lats": LATS.tolist(), "lons": LONS.tolist(), "variables": ["RH", "T", "U", "V"], "version": 2}
    return CACHE_DIR / "gfs-grid" / (hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest() + ".npz")


def fetch_grid(hours: int = 24) -> dict:
    path = _path(hours)
    with _lock:
        if path.is_file() and time.time() - path.stat().st_mtime < 3600:
            return load_grid(hours)
        X, times = get_gfs_forecast(forecast_hours=hours, past_hours=0, cache_path=None)
        if X.shape != (len(times), 17, 13, 4) or not len(times) or not np.isfinite(X).all():
            raise ValueError("Pronóstico GFS incompleto o fuera del contrato [H,17,13,4].")
        metadata = {"source": "Open-Meteo GFS global", "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    "resolution_km_approx": 27, "reference_run": None, "source_grid": "0.25 grados",
                    "units": ["%", "K", "m/s", "m/s"], "order": ["RH", "T", "U", "V"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        os.close(fd)
        try:
            np.savez_compressed(temp, X=X, times=times, metadata=np.asarray(json.dumps(metadata)))
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)
        return {"X": X, "times": times, "metadata": metadata}


def load_grid(hours: int = 24) -> dict:
    path = _path(hours)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        metadata["cache_age_seconds"] = max(0, time.time() - path.stat().st_mtime)
        return {"X": data["X"].copy(), "times": data["times"].copy(), "metadata": metadata}
