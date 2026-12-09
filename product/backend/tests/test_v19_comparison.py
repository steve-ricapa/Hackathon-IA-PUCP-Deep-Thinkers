"""Deferred comparison contract tests; no checkpoints, network or simulations."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from product.backend.app import main
from product.backend.app.schemas import SimulationRequest


class ComparisonContract(unittest.TestCase):
    def test_demo_uses_old_local_forecast_without_live_inference(self):
        times = np.array([f'20261208{hour:02d}' for hour in range(24)])
        coarse = np.zeros((24, 17, 13, 4))
        fine = np.ones((24, 70, 35, 4))
        meta = {'forecast_start_index': 0, 'forecast_start_utc_hour': times[0],
                'input_sha256': hashlib.sha256(coarse.tobytes()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'forecast.npz'
            np.savez(path, X=coarse, prediction=fine, times=times)
            with patch.object(main, 'latest_matching_cache', return_value=(path, meta)) as cache, \
                 patch.object(main, 'fetch_and_predict') as live:
                result = main.scenario_forecast('demo')
                live.assert_not_called()
                cache.assert_called_once_with(24)
            self.assertEqual(result['metadata']['weather_mode'], 'demo')
            np.testing.assert_array_equal(result['prediction'], fine)
            with patch.object(main, 'latest_matching_cache', return_value=(path, {**meta, 'input_sha256': 'bad'})):
                with self.assertRaises(HTTPException) as error:
                    main.scenario_forecast('demo')
                self.assertEqual(error.exception.status_code, 503)

    def test_missing_demo_never_falls_back_to_live(self):
        with patch.object(main, 'latest_matching_cache', return_value=None), patch.object(main, 'fetch_and_predict') as live:
            with self.assertRaises(HTTPException) as error:
                main.scenario_forecast('demo')
            live.assert_not_called()
        self.assertEqual(error.exception.status_code, 409)

    def test_rejects_different_territory(self):
        times = np.array(['2026120820', '2026120821'])
        source = {'X': np.zeros((2, 17, 13, 4)), 'times': times,
                   'prediction': np.zeros((2, 70, 35, 4)),
                   'metadata': {'forecast_start_index': 0, 'input_sha256': 'fixture'}}
        def simulate(request, weather):
            return {'configuration': {'terrain_fuel_sha256': request.source},
                    'weather': {'times_used': list(times)}, 'engine': 'ForeFire'}
        request = SimulationRequest(latitude=-9.54, longitude=-77.52, duration_hours=1)
        with patch.object(main, 'fetch_and_predict', return_value=source), \
             patch.object(main, '_create_simulation', side_effect=simulate):
            with self.assertRaises(HTTPException) as err:
                main.compare_gfs_v19(request)
        self.assertEqual(err.exception.status_code, 422)


if __name__ == '__main__':
    unittest.main()
