import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi import HTTPException

from product.backend.app import main
from product.backend.app.schemas import SimulationRequest


class WorkloadGuard(unittest.TestCase):
    def setUp(self):
        self.request = SimulationRequest(latitude=-9.548, longitude=-77.551, duration_hours=1)

    def test_overlapping_jobs_are_rejected_not_queued(self):
        started, finish = threading.Event(), threading.Event()

        def simulate(_):
            started.set()
            if not finish.wait(5):
                raise TimeoutError('test did not release simulation')
            return {'done': True}

        with patch.object(main, '_create_simulation', side_effect=simulate) as work, ThreadPoolExecutor() as pool:
            first = pool.submit(main.create_simulation, self.request)
            try:
                self.assertTrue(started.wait(2))
                for method, args in (
                    (main.create_simulation, (self.request,)),
                    (main.compare_gfs_v19, (self.request,)),
                    (main.refresh_weather, (24,)),
                    (main.refresh_gfs_grid, ()),
                ):
                    with self.assertRaises(HTTPException) as error:
                        method(*args)
                    self.assertEqual(error.exception.status_code, 409)
                self.assertEqual(main.health()['status'], 'ok')
                self.assertEqual(work.call_count, 1)
            finally:
                finish.set()
            self.assertEqual(first.result(timeout=2), {'done': True})
            self.assertEqual(main.create_simulation(self.request), {'done': True})

    def test_failure_releases_slot(self):
        with patch.object(main, '_create_simulation', side_effect=[HTTPException(422, 'invalid'), {'done': True}]):
            with self.assertRaises(HTTPException) as error:
                main.create_simulation(self.request)
            self.assertEqual(error.exception.status_code, 422)
            self.assertEqual(main.create_simulation(self.request), {'done': True})
