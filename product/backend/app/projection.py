"""UTM 18S for the bounded study domain; ForeFire coordinates are local metres."""
import numpy as np
from rasterio.warp import transform

CRS = "EPSG:32718"
SIZE_M = 4000.0


def origin(latitude: float, longitude: float, size_m: float = SIZE_M) -> tuple[float, float]:
    if not (-80 <= latitude < 0 and -78 <= longitude < -72):
        raise ValueError("La ubicación debe estar en UTM zona 18S; no se extrapola a otra zona.")
    east, north = transform("EPSG:4326", CRS, [longitude], [latitude])
    return east[0] - size_m / 2, north[0] - size_m / 2


def to_geographic(latitude: float, longitude: float, x, y, size_m: float = SIZE_M):
    west, south = origin(latitude, longitude, size_m)
    xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    lon, lat = transform(CRS, "EPSG:4326", (xa.ravel() + west).tolist(), (ya.ravel() + south).tolist())
    return np.asarray(lon).reshape(xa.shape), np.asarray(lat).reshape(ya.shape)
