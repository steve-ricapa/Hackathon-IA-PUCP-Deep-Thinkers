"""Prueba de integración en imagen Linux: velocidad direccional uniforme pareada."""
import json
import subprocess
import sys
from pathlib import Path
import unittest


WORKER = Path(__file__).resolve().parents[1] / "scripts" / "run_technical.py"


class ForeFireSensitivityTests(unittest.TestCase):
    def run_wind(self, u, v):
        result = subprocess.run([sys.executable, str(WORKER)], input=json.dumps({"u_ms": u, "v_ms": v, "model": "Rothermel"}),
                                text=True, capture_output=True, timeout=45, check=True)
        line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT_JSON="))
        return json.loads(line.removeprefix("RESULT_JSON="))["frames"][-1]["rings_m"][0]

    def test_rotating_uniform_wind_changes_front(self):
        east, north = self.run_wind(4, 0), self.run_wind(0, 4)
        self.assertNotEqual(east, north)
        self.assertGreater(max(x for x, _ in east), max(x for x, _ in north))
        self.assertGreater(max(y for _, y in north), max(y for _, y in east))


if __name__ == "__main__":
    unittest.main()
