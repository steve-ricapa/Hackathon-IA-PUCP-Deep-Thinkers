import unittest

import numpy as np

from .foundation import predict, reduce
from .pilot import duplicate_keep, episodes, regress
from .temporal import linear_aux


class Round31Test(unittest.TestCase):
    def test_prefix_projection_ignores_other_queries(self):
        r=np.random.default_rng(31); x=r.normal(size=(80,40)); y=r.normal(size=(80,9)); q=x[:4].copy()
        a,b,p=reduce(x,q,y); q[1:]+=50
        c,d,f=reduce(x,q,y)
        np.testing.assert_array_equal(a,c); np.testing.assert_allclose(b[:1],d[:1]); np.testing.assert_array_equal(p.components_,f.components_)

    def test_batch_dependent_estimator_uses_singletons(self):
        class Model:
            def predict(self,q): return q[:,0]-q[:,0].mean()
        p,ok=predict(Model(),np.arange(24).reshape(6,4))
        self.assertFalse(ok); np.testing.assert_array_equal(p,np.zeros(6))

    def test_fit_controls_constant_target(self):
        r=np.random.default_rng(31); x=r.normal(size=(60,6)); y=np.full((60,3),2.)
        for n in ('ridge','invariant','krr','near','trees'):
            np.testing.assert_allclose(regress(n,x,y,x[:6]),2.,atol=1e-12)

    def test_episodes_use_elapsed_hours_not_row_index(self):
        new=np.full((4,4),25.); old=new*2
        self.assertEqual(len(episodes(new,old,np.array([0,3,25,80]),0,24)),3)

    def test_fit_only_duplicate_rule(self):
        y=np.array([0,0,1,1,0])[:,None,None,None]
        np.testing.assert_array_equal(duplicate_keep(y),[True,False,True,False,True])

    def test_linear_aux_constant_with_missing_history(self):
        w=np.full((2,3,24),2.); w[:,:,:7]=np.nan
        np.testing.assert_array_equal(linear_aux(w),np.full((2,9),2.))


if __name__=='__main__': unittest.main()
