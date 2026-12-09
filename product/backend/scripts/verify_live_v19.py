"""Run the real local API and save a private, measured comparison (no test data)."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Private output directory')
    parser.add_argument('--url', default='http://localhost:8080')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    elapsed = {}

    def call(path, data=None, *, post=False):
        started = time.perf_counter()
        response = requests.request('POST' if post or data else 'GET', args.url + '/api/v1/' + path,
                                    json=data, timeout=1190)
        if not response.ok:
            raise RuntimeError(f'{path}: HTTP {response.status_code}: {response.text[:500]}')
        elapsed[path] = round(time.perf_counter() - started, 3)
        return response

    ready = call('readiness').json()
    if not ready['ready']:
        raise RuntimeError(f'Backend not ready: {ready}')
    refresh = call('weather/refresh?hours=24', post=True).json()
    first_http_seconds = elapsed['weather/refresh?hours=24']
    meta = refresh['metadata']
    assert meta['model'] == 'v19-8caa2fa' and meta['prediction_shape'][1:] == [70, 35, 4]
    assert meta['gfs_shape'][1:] == [17, 13, 4] and meta['channels'] == ['RH', 'T', 'U', 'V']
    assert meta['units'] == ['%', 'K', 'm/s', 'm/s']
    print('v19 forecast', json.dumps(refresh), 'HTTP seconds', first_http_seconds, flush=True)
    ranges = {}
    for var, unit in {'RH': '%', 'T': '°C', 'U': 'm/s', 'V': 'm/s', 'VPD': 'kPa'}.items():
        field = call(f"weather/field?variable={var}&time_index={meta['forecast_start_index']}").json()
        values = np.asarray(field['values'])
        assert values.shape == (70, 35) and np.isfinite(values).all() and field['unit'] == unit
        assert field['time'] == meta['forecast_start_utc_hour']
        assert field['resolution_km'] == 3
        assert np.all(np.diff(field['latitudes']) > 0) and np.all(np.diff(field['longitudes']) > 0)
        ranges[var] = [float(values.min()), float(values.max()), unit]
    assert ranges['RH'][0] >= 0 and ranges['RH'][1] <= 100 and ranges['VPD'][0] >= 0
    reused = call('weather/refresh?hours=24', post=True).json()
    assert reused['cached'] and reused['metadata']['input_sha256'] == meta['input_sha256']

    request = {'latitude': -9.548, 'longitude': -77.551, 'duration_hours': 3,
               'source': 'ai_3km', 'model': 'Rothermel'}
    paired = call('comparisons/gfs-v19', request).json()
    gfs, ai = paired['gfs'], paired['ai']
    assert ai['mode'] == 'ai_v19_experimental' and gfs['mode'] == 'gfs_experimental'
    assert ai['configuration'] == gfs['configuration'] and ai['configuration']['terrain'].startswith('Copernicus')
    assert ai['engine'] == gfs['engine'] == 'ForeFire 2.6.0 Rothermel'
    assert len(ai['frames']) == len(gfs['frames']) == 36
    assert ai['weather']['times_used'] == gfs['weather']['times_used']
    assert ai['weather']['provenance']['input_sha256'] == gfs['weather']['provenance']['input_sha256']
    assert np.asarray(ai['weather']['archive']['values']).shape == (3, 70, 35, 4)
    assert np.asarray(gfs['weather']['archive']['values']).shape == (3, 17, 13, 4)
    for sim in (gfs, ai):
        assert call(f"simulations/{sim['id']}").json() == sim
    replay_id = paired['replay_id']
    replay = call(f'replays/{replay_id}')
    assert hashlib.sha256(replay.content).hexdigest() == replay_id
    assert replay.json()['comparison']['signature'] == paired['signature']
    assert call(f'replays/{replay_id}/arrival').json()['features']
    (args.output / f'{replay_id}.json').write_bytes(replay.content)
    report = {'replay_id': replay_id, 'signature': paired['signature'], 'weather': meta,
              'first_refresh_http_seconds': first_http_seconds, 'first_refresh_cached': refresh['cached'],
              'field_ranges': ranges, 'api_seconds': elapsed, 'weather_differences': paired['weather_differences'],
              'last_intersection': paired['intersections'][-1],
              'scenarios': [{k: sim[k] for k in ('id', 'mode', 'duration_compute_seconds', 'configuration')}
                            | {'final_area_m2': sim['frames'][-1]['enclosed_area_m2'], 'hourly': sim['weather']['hourly']}
                            for sim in (gfs, ai)]}
    (args.output / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
