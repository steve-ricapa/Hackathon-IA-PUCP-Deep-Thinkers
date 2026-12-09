"""Deferred tests for UTM grid alignment; not executed in development-only session."""
import unittest
import numpy as np

from product.backend.app.landscape import build_fields
from product.backend.app.projection import to_geographic


class LandscapeProjectionTests(unittest.TestCase):
    def test_centres_align_with_utm_grid(self):
        static = {'wrf_lats': np.linspace(-10.5, -8., 70), 'wrf_lons': np.linspace(-78.5, -76.5, 35),
                  'dem': np.zeros((70, 35))}
        forecast = np.zeros((70, 35, 4))
        forecast[..., 2] = 4; forecast[..., 3] = -2
        grid = build_fields(-9.54368, -77.51632, static, forecast)
        lon, lat = to_geographic(-9.54368, -77.51632, 100, 100)
        self.assertAlmostEqual(grid['longitudes'][0, 0], float(lon), places=8)
        self.assertAlmostEqual(grid['latitudes'][0, 0], float(lat), places=8)
        np.testing.assert_allclose(grid['windU'], 4)
        np.testing.assert_allclose(grid['windV'], -2)
        self.assertEqual(grid['crs'], 'EPSG:32718')


if __name__ == '__main__':
    unittest.main()
