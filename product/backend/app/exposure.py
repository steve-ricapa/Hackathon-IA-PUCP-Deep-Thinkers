"""Screen public, attributed local GeoJSON against simulated perimeters."""
import json
from functools import lru_cache

from shapely.geometry import shape
from shapely.strtree import STRtree

from .config import CACHE_DIR
from .spatial_metrics import projected

ASSETS = CACHE_DIR / 'territory' / 'exposure.geojson'


@lru_cache(maxsize=2)
def _index(size, modified):
    data = json.loads(ASSETS.read_text(encoding='utf-8'))
    if data['type'] != 'FeatureCollection' or not data.get('source') or not data.get('license'):
        raise ValueError('GeoJSON territorial sin atribución o licencia.')
    features, geometries = [], []
    for feature in data['features']:
        props = feature['properties']
        geom = shape(feature['geometry'])
        if props.get('kind') not in ('settlement', 'road', 'infrastructure') or geom.is_empty or not geom.is_valid:
            raise ValueError('Elemento territorial incompatible.')
        if geom.geom_type not in ('Point', 'MultiPoint', 'LineString', 'MultiLineString', 'Polygon', 'MultiPolygon'):
            raise ValueError('Tipo de geometría territorial no admitido.')
        features.append({'name': str(props.get('name') or 'Sin nombre'), 'kind': props['kind']})
        geometries.append(geom)
    return STRtree(geometries), features, data['source'], data['license']


def exposure(geometry):
    try:
        stat = ASSETS.stat()
    except FileNotFoundError:
        return {'available': False, 'items': [], 'note': 'No se han preparado capas públicas de exposición.'}
    if stat.st_size > 8 * 1024 * 1024:
        raise ValueError('GeoJSON territorial supera 8 MiB; recórtelo al piloto.')
    tree, features, source, license_name = _index(stat.st_size, stat.st_mtime_ns)
    perimeter = shape(geometry)
    hits = tree.query(perimeter, predicate='intersects')
    perimeter_utm = projected(geometry)
    items = []
    for idx in sorted(hits.tolist()):
        asset = tree.geometries[idx]
        entry = dict(features[idx])
        if asset.geom_type in ('LineString', 'MultiLineString'):
            entry['intersecting_length_m'] = float(projected(asset.__geo_interface__).intersection(perimeter_utm).length)
        items.append(entry)
    return {'available': True, 'items': items, 'source': source, 'license': license_name,
            'note': 'Exposición potencial en el snapshot, no afectación ni población confirmadas.'}
