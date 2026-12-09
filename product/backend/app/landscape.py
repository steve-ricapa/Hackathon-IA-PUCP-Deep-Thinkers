"""Paisaje NetCDF3 compatible con FiretoNC, para un dominio métrico local acotado.

Convención NetCDF: [tiempo, altura, sur→norte, oeste→este]. Implementa el
formato publicado en tools/preprocessing/genForeFireCase.py de ForeFire.
El combustible uniforme es un supuesto, no un mapa de cobertura.
"""
from datetime import datetime
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import netcdf_file

from datos.gfs import LATS, LONS
from .projection import to_geographic, origin, CRS


def build_fields(lat: float, lon: float, static: dict, gfs: np.ndarray, size_m: float = 4000., n: int = 20) -> dict:
    if gfs.shape not in ((17, 13, 4), (70, 35, 4)) or not np.isfinite(gfs).all():
        raise ValueError("Se requiere campo finito GFS [17,13,4] o IA [70,35,4], RH/T/U/V.")
    step = size_m / n
    centers = (np.arange(n) + .5) * step
    xx, yy = np.meshgrid(centers, centers, indexing='xy')
    lons, lats = to_geographic(lat, lon, xx, yy, size_m)
    corners_lon, corners_lat = to_geographic(lat, lon, [0, size_m, 0, size_m], [0, 0, size_m, size_m], size_m)
    if (np.any(corners_lon < -78) or np.any(corners_lon >= -72)
            or np.any(corners_lat < -80) or np.any(corners_lat >= 0)):
        raise ValueError("El dominio local cruza el límite de UTM 18S.")
    if (lats.min() < static['wrf_lats'][0] or lats.max() > static['wrf_lats'][-1]
            or lons.min() < static['wrf_lons'][0] or lons.max() > static['wrf_lons'][-1]):
        raise ValueError("El dominio local completo debe quedar dentro de la grilla WRF oficial.")
    points = np.stack((lats, lons), axis=-1)
    dem = RegularGridInterpolator((static['wrf_lats'], static['wrf_lons']), static['dem'], bounds_error=True)(points)
    if gfs.shape[:2] == (17, 13):
        wind = RegularGridInterpolator((LATS[::-1], LONS), gfs[::-1], bounds_error=True)(points)
    else:
        wind = RegularGridInterpolator((static['wrf_lats'], static['wrf_lons']), gfs, bounds_error=True)(points)
    if not np.isfinite(dem).all() or not np.isfinite(wind).all():
        raise ValueError("El remuestreo de DEM o GFS produjo valores no finitos.")
    return {'altitude': dem, 'fuel': np.ones((n, n), dtype=np.int32), 'windU': wind[..., 2],
            'windV': wind[..., 3], 'latitudes': lats, 'longitudes': lons, 'resolution_m': step,
            'origin_utm': origin(lat, lon, size_m), 'crs': CRS}


def write_landscape(path: str, fields: dict, timestamp: str, size_m: float = 4000.) -> None:
    date = datetime.strptime(timestamp, '%Y%m%d%H')
    with netcdf_file(path, mode='w', version=1) as nc:
        nc.version = 'FF.1.0'
        domain = nc.createVariable('domain', 'c', ())
        domain.type = 'domain'
        for key, value in {'SWx': 0., 'SWy': 0., 'SWz': 0., 'Lx': size_m, 'Ly': size_m,
                           'Lz': 0., 't0': 0., 'Lt': 3600.}.items():
            setattr(domain, key, value)
        parameters = nc.createVariable('parameters', 'c', ())
        parameters.type = 'parameters'
        parameters.date = date.strftime('%Y-%m-%dT%H:00:00Z')
        parameters.duration = np.int32(360)
        parameters.refYear = np.int32(date.year)
        parameters.refDay = np.int32(date.timetuple().tm_yday)
        parameters.year = np.int32(date.year)
        parameters.month = np.int32(date.month)
        parameters.day = np.int32(date.day)
        for name in ('fuel', 'altitude', 'windU', 'windV'):
            array = np.asarray(fields[name])
            if array.ndim != 2 or not np.isfinite(array).all():
                raise ValueError(f"Campo inválido: {name}")
            ny, nx = array.shape
            for suffix, length in (('NT', 1), ('NZ', 1), ('NY', ny), ('NX', nx)):
                nc.createDimension(name + suffix, length)
            variable = nc.createVariable(name, 'i' if name == 'fuel' else 'd',
                                         tuple(name + suffix for suffix in ('NT', 'NZ', 'NY', 'NX')))
            variable[:] = array[None, None]
            variable.type = 'fuel' if name == 'fuel' else 'data'
