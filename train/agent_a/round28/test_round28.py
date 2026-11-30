import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.agent_a.round27.test_round27 import static
from .decomposition import Coarse
from .evaluate import oracle, stability
from .features import apply, innovation, lag_index, make_design
from .reduced_rank import estimator, fit, ridge_parts


class TestR28(unittest.TestCase):
    def test_rrr_full_matches_ridge_and_r13(self):
        from train.agent_a.round13.tensor import rrr
        rng=np.random.default_rng(28); x=rng.normal(size=(96,12)); x[:,0]=x[:,1]; y=rng.normal(size=(96,10)); a=.13
        full,v,s,l=ridge_parts(x,y,a); control=np.linalg.solve(x.T@x+len(x)*a*np.eye(12),x.T@y)
        np.testing.assert_allclose(full,control,atol=1e-12); np.testing.assert_allclose(l@v,control,atol=1e-12)
        p,_,c=rrr(x,x,y,a); np.testing.assert_allclose(x@l[:,:4]@v[:4],p[:,:4]@c[:4],atol=1e-11)
        self.assertLessEqual(np.linalg.matrix_rank(l[:,:4]@v[:4]),4)

    def test_rrr_prefers_low_variance_predictable_direction(self):
        rng=np.random.default_rng(28); x=rng.normal(size=(4000,2)); y=np.c_[6*rng.normal(size=len(x)),x[:,0]+.05*rng.normal(size=len(x))]
        mu,model=fit(x[:3000],y[:3000],.01,False)
        a,v=estimator(x[:3000],y[:3000],mu,model,'rrr',1,.01); b,w=estimator(x[:3000],y[:3000],mu,model,'eof',1,.01)
        self.assertGreater(abs(v[0,1]),.96); self.assertGreater(abs(w[0,0]),.96)
        self.assertLess(np.square(y[3000:]-mu-x[3000:]@a).mean(),np.square(y[3000:]-mu-x[3000:]@b).mean())

    def test_coarse_reconstruction_coordinates_and_units(self):
        rng=np.random.default_rng(28); a=rng.normal(size=(3,70,35,2)); st=static()
        self.assertTrue(np.all(np.diff(st['wrf_lats'])>0)); self.assertTrue(np.all(np.diff(st['gfs_lats'])<0))
        for n in (9,15,27): Coarse(st,n).check(a)

    def test_orthonormal_projector_and_offset_oracle(self):
        y=np.arange(12.).reshape(4,3); v=np.eye(3)[:1]; mu=np.array([1.,2.,3.]); p=oracle(y,mu,v)
        np.testing.assert_array_equal(p[:,0],y[:,0]); np.testing.assert_array_equal(p[:,1:],np.repeat(mu[None,1:],4,0))
        self.assertAlmostEqual(stability(v,-v)['projector_fro'],0.)

    def test_causal_history_innovation_and_gaps(self):
        rng=np.random.default_rng(28); x=rng.normal(size=(80,4)); h=np.r_[np.arange(35),np.arange(38,83)]
        idx,ok=lag_index(h,1); self.assertFalse(ok[35]); self.assertEqual(idx[35],35)
        np.testing.assert_array_equal(lag_index(h,3)[1][35],False)
        a=innovation(x,h,28); xx=x.copy(); xx[62:]+=1000; b=innovation(xx,h,28); np.testing.assert_allclose(a[:62],b[:62],atol=1e-11)
        np.testing.assert_array_equal(a[35],0.)

    def test_prefix_pca_unseen_and_serialize(self):
        rng=np.random.default_rng(28); x=rng.normal(size=(30,8)); z=rng.normal(size=(40,8)); rows={'earlier':{'A':x},'later':{'A':z}}
        a,state=make_design(rows,'A',[('earlier',np.arange(len(x)))],4); p=apply(state,rows['later'],'A'); z[15:]+=1e3
        _,other=make_design(rows,'A',[('earlier',np.arange(len(x)))],4)
        np.testing.assert_array_equal(a,apply(other,rows['earlier'],'A'))
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'state.npz'; np.savez_compressed(dest,**state)
            with np.load(dest,allow_pickle=False) as obj: np.testing.assert_allclose(apply(obj,rows['later'],'A')[:15],p[:15],atol=1e-12)


if __name__=='__main__': unittest.main()
