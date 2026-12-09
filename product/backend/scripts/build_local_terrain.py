"""Deferred, offline Cesium heightmap-1.0 generator for the Huaraz pilot."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from scipy.ndimage import map_coordinates

PILOT = (-77.70, -9.70, -77.40, -9.40)
MARGIN = .06  # outside the pilot only: blend to an explicitly non-DEM ellipsoid
BOUNDS = (PILOT[0] - MARGIN, PILOT[1] - MARGIN, PILOT[2] + MARGIN, PILOT[3] + MARGIN)
SAMPLES = 65


def pack_heightmap(heights, children):
    encoded = np.rint((np.asarray(heights) + 1000) * 5)
    if encoded.shape != (SAMPLES, SAMPLES) or not np.isfinite(encoded).all() or np.any((encoded < 0) | (encoded > 65535)):
        raise ValueError('Alturas fuera del contrato heightmap-1.0.')
    return encoded.astype('<u2').tobytes() + bytes((children, 0))  # child bits, all-land mask


def tiles_at(level):
    if level == 0:
        return {(0, 0), (1, 0)}
    step = 180 / 2 ** level
    w, s, e, n = BOUNDS
    return {(x, y) for x in range(math.floor((w + 180) / step), math.floor((e + 180) / step) + 1)
            for y in range(math.floor((s + 90) / step), math.floor((n + 90) / step) + 1)}


def generate(dem, geoid, output, max_level):
    # Read only the bounded destination. Geoid raster values must be N in metres,
    # with positive sign when the geoid lies above the WGS84 ellipsoid: h = H + N.
    if not 10 <= max_level <= 13:
        raise ValueError('Nivel máximo permitido: 10–13.')
    grid_size = 1512
    affine = from_bounds(*BOUNDS, grid_size, grid_size)
    def read(path):
        data = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), data, dst_transform=affine, dst_crs='EPSG:4326',
                      src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.bilinear,
                      num_threads=1, warp_mem_limit=64)
        if not np.isfinite(data).all():
            raise ValueError(f'Cobertura o datum incompletos para {path.name}; no se publica el tileset.')
        return data
    surface = read(dem) + read(geoid)
    levels = [tiles_at(i) for i in range(max_level + 1)]
    availability = []
    for z, tiles in enumerate(levels):
        available = []
        for x, y in sorted(tiles):
            step = 180 / 2 ** z
            west, south = -180 + x * step, -90 + y * step
            lon, lat = np.meshgrid(np.linspace(west, west + step, SAMPLES), np.linspace(south + step, south, SAMPLES))
            margin = np.minimum.reduce([lon - BOUNDS[0], BOUNDS[2] - lon, lat - BOUNDS[1], BOUNDS[3] - lat])
            weight = np.clip(margin / MARGIN, 0, 1)
            col, row = ~affine * (lon, lat)
            heights = map_coordinates(surface, [row - .5, col - .5], order=1, mode='nearest') * weight
            children = levels[z + 1] if z < max_level else set()
            mask = sum(1 << (dy * 2 + dx) for dy in (0, 1) for dx in (0, 1) if (2*x+dx, 2*y+dy) in children)
            target = output / str(z) / str(x) / f'{y}.terrain'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(gzip.compress(pack_heightmap(heights, mask), mtime=0))
            available.append({'startX': x, 'endX': x, 'startY': y, 'endY': y})
        availability.append(available)
    return availability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem', type=Path, required=True, help='Copernicus GLO-30 DSM, EGM2008 orthometric metres')
    parser.add_argument('--geoid', type=Path, required=True, help='EGM2008 undulation N in metres, georeferenced GeoTIFF')
    parser.add_argument('--geoid-source', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-level', type=int, default=13)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('El destino existe; use otro directorio para no sobrescribirlo.')
    def sha(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    provenance = {'dem_sha256': sha(args.dem), 'geoid_sha256': sha(args.geoid), 'geoid_source': args.geoid_source,
                  'vertical': 'EGM2008 H + N → WGS84 ellipsoidal m', 'pilot': PILOT,
                  'blend_bounds': BOUNDS, 'max_level': args.max_level, 'generator': 'huaraz-heightmap-v1'}
    version = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:20]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / 'tiles'
        available = generate(args.dem, args.geoid, staged, args.max_level)
        layer = {'tilejson': '2.1.0', 'format': 'heightmap-1.0', 'version': version,
                 'scheme': 'tms', 'projection': 'EPSG:4326', 'tiles': ['{z}/{x}/{y}.terrain?v={version}'],
                 'available': available, 'bounds': [-180, -90, 180, 90], 'pilot': PILOT,
                 'attribution': 'Copernicus DEM GLO-30 · Copernicus Programme'}
        (staged / 'vertical-provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        (staged / 'layer.json').write_text(json.dumps(layer), encoding='utf-8')
        staged.rename(args.output)


if __name__ == '__main__':
    main()
