"""Exact planar comparison in UTM 18S; invalid geometry is not silently repaired."""
from rasterio.warp import transform as project
from shapely.geometry import shape, Polygon, MultiPolygon, mapping
from shapely.geometry.polygon import orient
from shapely.ops import transform
from .projection import to_geographic


def perimeter_geometry(rings, lat, lon):
    """Infer nesting by containment; do not silently fix crossing fronts."""
    parts = sorted((Polygon(ring) for ring in rings), key=lambda part: -part.area)
    parents, depths = [], []
    for i, part in enumerate(parts):
        if not part.is_valid or part.area <= 0:
            raise ValueError('Anillo de ForeFire inválido.')
        parent = next((j for j in range(i - 1, -1, -1) if parts[j].contains(part)), None)
        parents.append(parent)
        depths.append(0 if parent is None else depths[parent] + 1)
    result = MultiPolygon([orient(Polygon(p.exterior.coords, [parts[j].exterior.coords for j in range(i + 1, len(parts))
                           if parents[j] == i])) for i, p in enumerate(parts) if depths[i] % 2 == 0])
    if not result.is_valid:
        raise ValueError('Los anillos de ForeFire se superponen o tienen topología inválida.')
    return mapping(transform(lambda x, y: to_geographic(lat, lon, x, y), result)), float(result.area)


def projected(geometry):
    def utm(x, y, z=None):
        east, north = project('EPSG:4326', 'EPSG:32718', list(x), list(y))
        return (east, north) if z is None else (east, north, z)
    feature = shape(geometry)
    if not feature.is_valid:
        raise ValueError('Perímetro inválido; intersección no disponible sin corrección explícita.')
    return transform(utm, feature)


def perimeter_metrics(a: dict, b: dict):
    left, right = projected(a), projected(b)
    return {'area_m2': float(left.intersection(right).area),
            'symmetric_difference_m2': float(left.symmetric_difference(right).area)}


def intersection_area_m2(a: dict, b: dict) -> float:
    return perimeter_metrics(a, b)['area_m2']


def arrival_bands(frames):
    """Each band contains only territory first enclosed at that saved snapshot."""
    from shapely import set_precision
    # Shared sub-millimetre grid prevents residual slivers from repeated overlays
    # in geographic coordinates; far below ForeFire's discretisation.
    precision_degrees = 1e-9
    covered = MultiPolygon()
    features = []
    for frame in frames:
        geometry = shape(frame['geometry'])
        if not geometry.is_valid:
            raise ValueError('Tiempo de llegada no disponible: perímetro inválido.')
        geometry = set_precision(geometry, precision_degrees)
        new = geometry.difference(covered)
        polygons = [new] if new.geom_type == 'Polygon' else [p for p in getattr(new, 'geoms', ()) if p.geom_type == 'Polygon']
        if not new.is_empty and polygons:
            features.append({'type': 'Feature', 'geometry': mapping(MultiPolygon(polygons)),
                             'properties': {'elapsed_seconds': frame['elapsed_seconds']}})
        covered = geometry.union(covered)
    return {'type': 'FeatureCollection', 'features': features}
