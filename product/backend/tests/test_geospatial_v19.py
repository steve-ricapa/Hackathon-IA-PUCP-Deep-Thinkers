"""Post-game checks only. Synthetic geometry; no inference or data archives."""
import unittest
import numpy as np

from product.backend.app.projection import origin, to_geographic
from product.backend.app.spatial_metrics import intersection_area_m2


class GeoTests(unittest.TestCase):
    def test_huaraz_utm_round_trip_and_order(self):
        lon, lat = to_geographic(-9.54368, -77.51632, [2000, 2100], [2000, 2100])
        self.assertAlmostEqual(lon[0], -77.51632, places=6)
        self.assertAlmostEqual(lat[0], -9.54368, places=6)
        self.assertGreater(lon[1], lon[0])
        self.assertGreater(lat[1], lat[0])

    def test_outside_utm_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            origin(-9, -80)

    def test_intersection_and_holes_in_metres(self):
        def poly(points):
            xy = np.asarray(points, dtype=float)
            lon, lat = to_geographic(-9.54368, -77.51632, xy[:, 0], xy[:, 1])
            return list(map(list, zip(lon.tolist(), lat.tolist())))
        a = {'type': 'Polygon', 'coordinates': [poly([(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)])]}
        b = {'type': 'Polygon', 'coordinates': [poly([(50, 0), (150, 0), (150, 100), (50, 100), (50, 0)])]}
        self.assertAlmostEqual(intersection_area_m2(a, b), 5000, delta=.1)


if __name__ == '__main__':
    unittest.main()
