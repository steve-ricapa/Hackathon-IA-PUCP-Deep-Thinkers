import unittest

import numpy as np
import torch

from train.test_shared import static_fields
from .model import RegionalCNN
from .integrate import compose, candidates


class RegionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_models_and_capacity(self):
        sizes=[]
        for k in ('LOCAL','GLOBAL-MATCHED','HYBRID-MATCHED'):
            model=RegionalCNN(static_fields(),k,seasonal=True)
            y=model(torch.randn(2,3,17,13,4),torch.tensor([[0.,0.,1.],[12.,1.,0.]]),torch.zeros(2,3,dtype=torch.bool))
            self.assertEqual(tuple(y.shape),(2,70,35,4))
            y.square().mean().backward()
            self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in model.parameters()))
            sizes.append(sum(x.numel() for x in model.parameters()))
        self.assertLess(max(sizes)/min(sizes),1.07)

    def test_wind_specialist_never_changes_rh_t(self):
        p=np.ones((3,2,2,4),dtype='float32')
        spec=candidates({}, {'wind':{}})['R3+B/wind@0.3']
        out=compose(p,spec,{'B/wind':np.zeros_like(p)})
        np.testing.assert_array_equal(out[...,:2],p[...,:2]); np.testing.assert_allclose(out[...,2:],.7)
