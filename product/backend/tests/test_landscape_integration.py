"""Ensayos pareados del lector real ForeFire con paisajes enteramente sintéticos."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from product.backend.app.landscape import write_landscape

WORKER = Path(__file__).resolve().parents[1] / 'scripts' / 'run_technical.py'


class LandscapeTests(unittest.TestCase):
    def run_case(self, wind, slope, fuel):
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / 'landscape.nc')
            x = np.arange(20, dtype=float)[None, :]
            fields = {'altitude': np.broadcast_to(slope * x * 200, (20, 20)).copy(),
                      'fuel': np.broadcast_to(fuel, (20, 20)).copy(), 'windU': np.broadcast_to(wind, (20, 20)).copy(),
                      'windV': np.zeros((20, 20))}
            write_landscape(path, fields, '2026120719')
            proc = subprocess.run([sys.executable, str(WORKER)], input=json.dumps({'u_ms': 0, 'v_ms': 0,
                                  'model': 'Rothermel', 'landscape_path': path}), capture_output=True,
                                  text=True, timeout=45, check=True)
            line = next(s for s in proc.stdout.splitlines() if s.startswith('RESULT_JSON='))
            return json.loads(line.split('=', 1)[1])['frames'][-1]['rings_m'][0]

    def test_loaded_wind_changes_front(self):
        east = self.run_case(4, 0, 1)
        west = self.run_case(-4, 0, 1)
        self.assertGreater(max(x for x, y in east), max(x for x, y in west))

    def test_spatial_wind_gradient_changes_front(self):
        gradient = np.linspace(0, 8, 20)[None, :]
        self.assertNotEqual(self.run_case(4, 0, 1), self.run_case(gradient, 0, 1))

    def test_loaded_fuel_changes_front(self):
        self.assertNotEqual(self.run_case(4, 0, 1), self.run_case(4, 0, 2))

    def test_spatial_fuel_boundary_changes_front(self):
        split = np.ones((20, 20), dtype=int)
        split[:, 10:] = 2
        self.assertNotEqual(self.run_case(4, 0, 1), self.run_case(4, 0, split))

    def test_loaded_slope_changes_front(self):
        self.assertNotEqual(self.run_case(4, 0, 1), self.run_case(4, .2, 1))


if __name__ == '__main__':
    unittest.main()
