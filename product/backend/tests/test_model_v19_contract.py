"""Static-contract checks for later execution; no test.npz or inference."""
import unittest
from modelo import v19


class V19Contract(unittest.TestCase):
    def test_gp_and_ensemble_versions(self):
        self.assertEqual(v19.TAU_GP, 60.)
        self.assertEqual(v19.LAM_GP, .5)
        self.assertEqual(v19.SEMILLAS_UNET, (0, 1000))
        self.assertFalse(v19.USAR_UNETS_A)
        for base, final in zip(v19.RECETAS, v19.RECETAS_FINAL):
            for before, after in zip(base, final):
                self.assertEqual(after['lam'], before['lam'] * .5)


if __name__ == '__main__':
    unittest.main()
