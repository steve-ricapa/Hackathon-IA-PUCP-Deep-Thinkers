import unittest

import numpy as np
import torch

from train.test_shared import static_fields
from .integrate import apply
from .model import Model, FourierResidual
from .run import ARMS, contract


class SpectralTests(unittest.TestCase):
    def test_forward_backward_capacity(self):
        torch.set_num_threads(2)
        sizes=[]
        for arm in ARMS:
            model=Model(static_fields(),arm)
            x=torch.randn(2,3,17,13,4); h=torch.tensor([0,21]); m=torch.zeros((2,3),dtype=torch.bool)
            out=model(x,h,m); self.assertEqual(out.shape,(2,70,35,4)); out.square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
            sizes.append(sum(p.numel() for p in model.parameters()))
        self.assertLess(max(sizes)/min(sizes),1.05)
        self.assertEqual(sizes[2],sizes[3])

    def test_remote_input_affects_local_features(self):
        torch.manual_seed(0); m=FourierResidual(8)
        x=torch.randn(1,14,17,13,requires_grad=True); m(x)[0,0,12,7].backward()
        self.assertGreater(float(x.grad[...,0,0].abs().sum()),0.)

    def test_specialist_changes_only_wind(self):
        b=np.ones((2,2,2,4),dtype='float32'); p=apply(b,{('B','wind'):np.zeros_like(b)},[('B','wind',.3)])
        np.testing.assert_array_equal(p[...,:2],b[...,:2]); np.testing.assert_allclose(p[...,2:],.7)

    def test_protocol(self):
        _,lock,bounds=contract(); self.assertTrue(lock.is_absolute())
        self.assertEqual(bounds['C0'][1],bounds['C1'][0]); self.assertEqual(bounds['C2'][1],bounds['C3'][0])
