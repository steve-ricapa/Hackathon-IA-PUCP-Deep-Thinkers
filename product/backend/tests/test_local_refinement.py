"""Deferred fixtures only: no ForeFire, checkpoint loads or external requests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from shapely.geometry import shape

from product.backend.app.firms import hotspots_for_domain, parse_csv
from product.backend.app.replay import replay_path, save_replay
from product.backend.app.spatial_metrics import arrival_bands, perimeter_geometry, perimeter_metrics
from product.backend.scripts.build_local_terrain import pack_heightmap, tiles_at


def square(x, y, size):
    return [(x, y), (x + size, y), (x + size, y + size), (x, y + size), (x, y)]


class TerrainContract(TestCase):
    def test_heightmap_little_endian_and_flags(self):
        payload = pack_heightmap(np.full((65, 65), 3150.2), 5)
        self.assertEqual(len(payload), 65 * 65 * 2 + 2)
        self.assertEqual(int.from_bytes(payload[:2], 'little'), 20751)
        self.assertEqual(payload[-2:], bytes([5, 0]))

    def test_available_tiles_have_parents(self):
        self.assertEqual(tiles_at(0), {(0, 0), (1, 0)})
        for level in range(1, 14):
            self.assertTrue({(x // 2, y // 2) for x, y in tiles_at(level)} <= tiles_at(level - 1))


class FrontContract(TestCase):
    def test_nested_hole_and_detached_front(self):
        geometry, area = perimeter_geometry([square(20, 20, 20), square(0, 0, 100), square(150, 0, 20)], -9.54, -77.52)
        self.assertEqual(area, 10000)
        self.assertEqual(sorted(len(part.interiors) for part in shape(geometry).geoms), [0, 1])
        self.assertAlmostEqual(perimeter_metrics(geometry, geometry)['symmetric_difference_m2'], 0)

    def test_arrival_never_recounts_a_previously_enclosed_region(self):
        a, _ = perimeter_geometry([square(0, 0, 100)], -9.54, -77.52)
        b, _ = perimeter_geometry([square(20, 0, 100)], -9.54, -77.52)
        bands = arrival_bands([{'elapsed_seconds': i * 300, 'geometry': g} for i, g in enumerate([a, b, a], 1)])['features']
        self.assertEqual([f['properties']['elapsed_seconds'] for f in bands], [300, 600])
        self.assertAlmostEqual(shape(bands[0]['geometry']).intersection(shape(bands[1]['geometry'])).area, 0)


class DataContract(TestCase):
    def test_firms_bounds_and_utc(self):
        columns = 'latitude,longitude,acq_date,acq_time,satellite,confidence\n'
        features = parse_csv(columns + '-9.5,-77.5,2026-12-08,34,NOAA-20,n\n-6,-77.5,2026-12-08,34,NOAA-20,n\n', (-78, -10, -77, -9))
        self.assertEqual(len(features), 1)
        self.assertEqual(features[0]['properties']['observed_at'], '2026-12-08T00:34:00+00:00')

    def test_firms_failure_is_not_an_empty_success(self):
        with patch('product.backend.app.firms._fetch', side_effect=ValueError('bad upstream')):
            response = hotspots_for_domain('fixture', {'west': -78, 'south': -10, 'east': -77, 'north': -9})
        self.assertFalse(response['available'])

    def test_replay_roundtrip_and_tamper_detection(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder)
            key = save_replay({'signature': 'fixture'}, archive)
            path = replay_path(key, archive)
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                replay_path(key, archive)
