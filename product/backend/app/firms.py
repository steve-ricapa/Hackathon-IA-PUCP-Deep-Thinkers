"""Bounded NASA FIRMS Area API; never send the server key to the browser."""
import csv
from datetime import datetime, timezone
from functools import lru_cache
import io
import math
import time
from urllib.parse import quote

import requests

SOURCE = 'VIIRS_NOAA20_NRT'
LIMIT = 1_000_000


def parse_csv(text, bounds):
    reader = csv.DictReader(io.StringIO(text))
    required = {'latitude', 'longitude', 'acq_date', 'acq_time', 'satellite', 'confidence'}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError('Respuesta VIIRS sin cabecera válida.')
    west, south, east, north = bounds
    features = []
    for row in reader:
        try:
            lat, lon = float(row['latitude']), float(row['longitude'])
            when = datetime.strptime(row['acq_date'] + row['acq_time'].zfill(4), '%Y-%m-%d%H%M').replace(tzinfo=timezone.utc)
        except (ValueError, TypeError, AttributeError):
            continue
        if math.isfinite(lat) and math.isfinite(lon) and west <= lon <= east and south <= lat <= north:
            features.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [lon, lat]},
                             'properties': {'observed_at': when.isoformat(), 'satellite': row['satellite'], 'confidence': row['confidence']}})
    return features


@lru_cache(maxsize=4)
def _fetch(key, bounds, window):
    area = ','.join(str(value) for value in bounds)
    url = f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{quote(key, safe="")}/{SOURCE}/{area}/2'
    with requests.get(url, stream=True, timeout=(5, 10), allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError('FIRMS rechazó la consulta.')
        body = bytearray()
        for chunk in response.iter_content(65536):
            body.extend(chunk)
            if len(body) > LIMIT:
                raise ValueError('FIRMS superó el límite de respuesta.')
    return parse_csv(body.decode('utf-8-sig'), bounds)


def hotspots_for_domain(key, bounds):
    result = {'type': 'FeatureCollection', 'features': [], 'available': False, 'source': f'NASA FIRMS · {SOURCE}'}
    if not key:
        return {**result, 'message': 'NASA FIRMS requiere una MAP_KEY configurada en el servidor.'}
    try:
        features = _fetch(key, tuple(bounds[k] for k in ('west', 'south', 'east', 'north')), int(time.time() // 900))
    except (requests.RequestException, ValueError):
        return {**result, 'message': 'NASA FIRMS no está disponible en este momento.'}
    return {**result, 'available': True, 'features': features,
            'message': 'Anomalías térmicas, no incendios confirmados.' if features else 'Sin detecciones en los dos días consultados.'}
