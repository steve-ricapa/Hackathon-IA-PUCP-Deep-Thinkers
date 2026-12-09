import tempfile
import unittest
from datetime import timedelta
from unittest.mock import patch
from pathlib import Path

import numpy as np

from datos.gfs import _fetch_chunk, normalize_hourly
from product.backend.app import weather
from product.backend.app.fields import select_weather_field
from product.backend.app import simulations
from product.backend.app.gfs_point import get_gfs_point
from product.backend.app.weather import _cache_key


class WeatherContractTests(unittest.TestCase):
    @patch('datos.gfs.requests.get')
    def test_gfs_disables_elevation_adjustments_per_point(self, get):
        get.return_value.status_code = 200
        get.return_value.json.return_value = [{}, {}]
        self.assertEqual(len(_fetch_chunk([-9.25, -9.5], [-77.5, -77.75], 48, 72)), 2)
        params = get.call_args.kwargs['params']
        self.assertEqual(params['elevation'], 'nan,nan')
        self.assertEqual(params['cell_selection'], 'nearest')

    def test_fresh_inference_cache_reloads_without_fetching_gfs(self):
        now = weather.datetime.now(weather.timezone.utc)
        times = [(now + timedelta(hours=i)).strftime('%Y%m%d%H') for i in range(-25, 50)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'forecast.npz'
            np.savez(path, X=np.ones((75, 17, 13, 4)), times=times, prediction=np.ones((75, 70, 35, 4)))
            metadata = {'forecast_hours': 24, 'forecast_start_utc_hour': times[24], 'forecast_start_index': 24}
            with patch.object(weather, 'model_missing', return_value=[]), \
                 patch.object(weather, 'latest_matching_cache', return_value=(path, metadata)), \
                 patch('datos.gfs.get_gfs_forecast') as fetch:
                result = weather.fetch_and_predict(24)
        self.assertTrue(result['cached'])
        self.assertEqual(result['prediction'].shape, (75, 70, 35, 4))
        self.assertEqual(result['metadata']['forecast_start_index'], 25)
        fetch.assert_not_called()

    @patch("product.backend.app.gfs_point.requests.get")
    def test_gfs_point_independent_of_model_artifacts(self, get):
        get.return_value.json.return_value = {"latitude": -9.5, "longitude": -77.5, "hourly": {
            "time": ["2026-12-07T18:00"], "temperature_2m": [16.4],
            "relative_humidity_2m": [83], "wind_speed_10m": [4], "wind_direction_10m": [270]}}
        result = get_gfs_point(-9.53, -77.53)
        self.assertEqual(result["resolution_km_approx"], 27)
        self.assertAlmostEqual(result["frames"][0]["u_ms"], 4)
        self.assertAlmostEqual(result["frames"][0]["v_ms"], 0, places=6)
        self.assertEqual(result["frames"][0]["time"], "2026-12-07T18:00Z")

    def test_open_meteo_units_and_wind_components(self):
        hourly = {
            "relative_humidity_2m": [50, 50, 50, 50],
            "temperature_2m": [0, 10, -5, 20],
            "wind_speed_10m": [4, 4, 4, 4],
            "wind_direction_10m": [0, 90, 180, 270],
        }
        got = normalize_hourly(hourly)
        self.assertEqual(got.shape, (4, 4))
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got[:, 0], 50)
        np.testing.assert_allclose(got[:, 1], np.array([273.15, 283.15, 268.15, 293.15]), atol=1e-5)
        np.testing.assert_allclose(got[:, 2], [0, -4, 0, 4], atol=1e-6)
        np.testing.assert_allclose(got[:, 3], [-4, 0, 4, 0], atol=1e-6)

    def test_prediction_cache_key_tracks_horizon(self):
        self.assertNotEqual(_cache_key(24), _cache_key(48))
        self.assertEqual(_cache_key(24), _cache_key(24))
        self.assertNotEqual(_cache_key(24, ['2026120800'], 'a'), _cache_key(24, ['2026120801'], 'a'))
        self.assertNotEqual(_cache_key(24, ['2026120800'], 'a'), _cache_key(24, ['2026120800'], 'b'))

    def test_weather_field_preserves_orientation_and_vector_direction(self):
        prediction = np.zeros((70, 35, 4), dtype=np.float32)
        prediction[..., 1] = 273.15
        prediction[0, 0, 2:4] = [0, -4]
        prediction[0, 1, 2:4] = [-4, 0]
        speed, unit, bearing = select_weather_field(prediction, "wind_speed")
        self.assertEqual(speed.shape, (70, 35))
        self.assertEqual(unit, "m/s")
        self.assertEqual(bearing[0, 0], 180)
        self.assertEqual(bearing[0, 1], 270)
        temp, unit, _ = select_weather_field(prediction, "T")
        self.assertEqual(unit, "°C")
        self.assertAlmostEqual(float(temp[0, 0]), 0.0, places=4)


class SimulationStorageTests(unittest.TestCase):
    def test_roundtrip_and_reject_path_traversal(self):
        old = simulations.DIRECTORY
        with tempfile.TemporaryDirectory() as folder:
            simulations.DIRECTORY = Path(folder)
            try:
                ident = simulations.save_simulation({"mode": "technical_synthetic", "frames": [{"elapsed_seconds": 30}]})
                self.assertEqual(simulations.get_simulation(ident)["frames"][0]["elapsed_seconds"], 30)
                self.assertEqual(simulations.list_simulations()[0]["id"], ident)
                with self.assertRaises(ValueError):
                    simulations.get_simulation("../../other")
            finally:
                simulations.DIRECTORY = old

    def test_domain_uses_static_grid_bounds_without_reordering(self):
        original = weather.DATA_DIR
        with tempfile.TemporaryDirectory() as directory:
            weather.DATA_DIR = Path(directory)
            try:
                np.savez(Path(directory) / "static.npz", dem=np.ones((70, 35), dtype=np.float32),
                         wrf_lats=np.linspace(-10, -9, 70), wrf_lons=np.linspace(-78, -77, 35),
                         gfs_lats=np.linspace(-7, -11, 17), gfs_lons=np.linspace(-79, -76, 13))
                result = weather.domain()
                self.assertEqual(result["model_grid"], {"rows": 70, "cols": 35})
                self.assertEqual(result["bounds"], {"south": -10.0, "north": -9.0, "west": -78.0, "east": -77.0})
            finally:
                weather.DATA_DIR = original


if __name__ == "__main__":
    unittest.main()
