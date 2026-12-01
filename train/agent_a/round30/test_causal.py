import unittest

import numpy as np
import torch

from train.agent_a.round27.test_round27 import static
from train.shared.geo import bilinear
from .causal import CELLS, Net, aggregate, crop_mask, fold_indices, make_windows


class CausalTest(unittest.TestCase):
    def test_purge_and_gap(self):
        h = np.delete(np.arange(96),[4,8,51]); tr,va,n,y = fold_indices(h,60,84)
        self.assertTrue((h[y[tr]]==h[tr,None]+np.arange(3)).all())
        self.assertLess(h[y[tr].max()],36)
        self.assertEqual(h[va[0]],60)

    def test_support_preserves_bilinear(self):
        s = static(); x = np.random.default_rng(30).normal(size=(30,17,13,4)); m = crop_mask(s)
        np.testing.assert_array_equal(bilinear(x,s),bilinear(np.where(m[None,:,:,None],x,0),s))
        h = np.delete(np.arange(33),[5,10,18]); p=x.copy(); p[20:]+=200
        for cell in CELLS:
            a=make_windows(x,h,cell,m); b=make_windows(p,h,cell,m)
            np.testing.assert_array_equal(a[:20],b[:20]); self.assertEqual(a.shape,(30,35,17,13))
        hidden=x.copy(); hidden[:,~m]+=500
        np.testing.assert_array_equal(make_windows(x,h,'LR',m),make_windows(hidden,h,'LR',m))
        self.assertTrue((make_windows(x,h,'SR',m)[:,15:]==0).all())

    def test_aggregate_same_target_missing_and_future(self):
        h=np.array([0,1,3,4,6,7]); f=h[:,None,None]+np.arange(3)[None,:,None]
        a,_,avail=aggregate(h,f,np.arange(len(h)))
        np.testing.assert_allclose(a[:,0],h)
        np.testing.assert_array_equal(avail[2],[True,False,True])
        f[4:]+=5000
        b,_,_=aggregate(h,f,np.arange(4)); np.testing.assert_allclose(a[:4],b)

    def test_net_shapes_and_reproducible_initializer(self):
        torch.set_num_threads(2); shapes=[]
        for cell in CELLS:
            torch.manual_seed(30); m=Net(static()); shapes.append(sum(p.numel() for p in m.parameters()))
            self.assertEqual(tuple(m(torch.zeros(2,35,17,13),torch.tensor([22,23])).shape),(2,3,4,70,35))
        self.assertEqual(len(set(shapes)),1)


if __name__=='__main__': unittest.main()
