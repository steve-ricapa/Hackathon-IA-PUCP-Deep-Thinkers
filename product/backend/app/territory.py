"""Public COG tiles, cached for the bounded Huaraz pilot, not a fuel inventory."""
import os
from pathlib import Path
import tempfile

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
import requests

from .config import CACHE_DIR

PILOT = (-77.70, -9.70, -77.40, -9.40)  # west, south, east, north
TILES = {
    "worldcover": "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_S12W078_Map.tif",
    "copernicus": "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S10_00_W078_00_DEM/Copernicus_DSM_COG_10_S10_00_W078_00_DEM.tif",
}
# Indicative only: ForeFire example fuels 1 and 2; zero-height row 3 is nonburnable.
FUEL = {10: 2, 20: 2, 30: 1, 40: 1, 50: 3, 60: 3, 70: 3, 80: 3, 90: 2, 95: 2, 100: 1}


def cached_tile(name: str) -> Path:
    folder = CACHE_DIR / "territory"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.tif"
    if path.is_file() and path.stat().st_size:
        return path
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".download")
    try:
        with os.fdopen(fd, "wb") as dest, requests.get(TILES[name], stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                dest.write(chunk)
        with rasterio.open(tmp) as ds:
            if ds.count != 1 or ds.crs is None:
                raise ValueError("Mosaico territorial incompatible")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def pilot_fields(latitudes: np.ndarray, longitudes: np.ndarray, origin_utm: tuple[float, float], resolution_m: float) -> dict | None:
    bounds = (float(longitudes.min()), float(latitudes.min()), float(longitudes.max()), float(latitudes.max()))
    w, s, e, n = PILOT
    if not (w <= bounds[0] < bounds[2] <= e and s <= bounds[1] < bounds[3] <= n):
        return None
    shape = latitudes.shape
    transform = from_origin(origin_utm[0], origin_utm[1] + shape[0] * resolution_m, resolution_m, resolution_m)
    result = {}
    for name, resampling in (("worldcover", Resampling.nearest), ("copernicus", Resampling.bilinear)):
        with rasterio.open(cached_tile(name)) as source:
            array = np.full(shape, np.nan, dtype=np.float32)
            reproject(source=rasterio.band(source, 1), destination=array, src_transform=source.transform,
                      src_crs=source.crs, src_nodata=source.nodata, dst_transform=transform,
                      dst_crs="EPSG:32718", dst_nodata=np.nan, resampling=resampling)
        if not np.isfinite(array).all():
            raise ValueError(f"Cobertura incompleta en {name}")
        result[name] = array[::-1].copy()
    classes = result["worldcover"].astype(np.int32)
    if not set(np.unique(classes)).issubset(FUEL):
        raise ValueError("Clase WorldCover desconocida; no se asigna combustible")
    result["fuel"] = np.vectorize(FUEL.__getitem__, otypes=[np.int32])(classes)
    return result
