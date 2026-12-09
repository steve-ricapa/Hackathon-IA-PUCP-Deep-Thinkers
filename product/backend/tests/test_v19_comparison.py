"""Deferred comparison contract tests; no checkpoints, network or simulations."""
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from product.backend.app import main
from product.backend.app.schemas import SimulationRequest


class ComparisonContract(unittest.TestCase):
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
