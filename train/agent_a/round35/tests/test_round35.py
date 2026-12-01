import unittest
from unittest.mock import patch

import numpy as np

from .. import run
from ..circular import turn,sector,polar_oracles,expectation,speed
from ..classifiers import base_rates,fit_logistic,binary_metrics,sector_metrics
from ..events import labels,lookup,tiles,reduce
from ..experts import fit_experts
from ..historical import enhance,oof
from ..integration import blend,blend_fit
from ..regional import prepare
from ..diagnostics import audit_dp,synthesis,metrics


def ts(n, start='2024-04-01'):
    return np.datetime64(start,'h')+np.arange(n).astype('timedelta64[h]')


def vec(deg):
    d=np.deg2rad(deg); return np.stack((np.cos(d),np.sin(d)),-1)


def static():
    la=np.linspace(-10,-8,70); lo=np.linspace(-78,-77,35)
    return dict(wrf_lats=la,wrf_lons=lo,gfs_lats=np.linspace(-7,-11,17),gfs_lons=np.linspace(-79,-76,13),
                dem=np.sin(la[:,None])*np.cos(lo[None,:])*1000)


def grid(s):
    from train.agent_a.round16.operators import Grid
    return Grid(s,9)


class R35(unittest.TestCase):
    def test_circular_wrap_and_opposition(self):
        self.assertAlmostEqual(turn(vec(359),vec(1)),2)
        np.testing.assert_array_equal(sector(vec([359,1,90,180,270]),4),[0,0,1,2,3])
        self.assertEqual(sector(np.zeros(2),4),4)
        np.testing.assert_array_equal(expectation(np.array([.5,.5]),np.array([[2.,0.],[-2.,0.]])),[0,0])

    def test_direction_and_speed_preserve_requested_quantity(self):
        b=vec([90,180,270])*2; y=vec([0,270,0])*4
        d,a=polar_oracles(b,y); np.testing.assert_allclose(speed(d),speed(b)); np.testing.assert_allclose(turn(d,y),0,atol=1e-10)
        np.testing.assert_allclose(speed(a),speed(y)); np.testing.assert_allclose(turn(a,b),0,atol=1e-10)
        p,_=polar_oracles(b,y*0); np.testing.assert_array_equal(p,b)

    def test_labels_missing_calm_and_coherence(self):
        t=ts(5)[[0,1,3,4]]; v=vec([359,1,85,1]); q=labels(t,v)
        np.testing.assert_array_equal(q['available'],[False,False,True,True]); np.testing.assert_array_equal(q['event'],[False,False,True,False]);
        z=v.copy(); z[2]*=.2; self.assertEqual(labels(t,z)['rotclass'][2],4)
        w=np.broadcast_to(v[:,None,None],(4,8,6,2)).copy(); m=tiles(w.shape[1:-1]); a=labels(t,w,m)
        self.assertEqual(a['event'][2].sum(),12); w[2,:2,:2]=vec(359); self.assertEqual(labels(t,w,m)['event'][2].sum(),11)
        h,ok=lookup(t,w,3); np.testing.assert_array_equal(h[2],w[0]); self.assertFalse(ok[1])

    def test_dp_and_fixed_detail(self):
        s=static(); g=grid(s); audit_dp(g,s['dem'].shape); r=np.random.default_rng(35); b=r.normal(size=(4,70,35,4)); co=r.normal(size=(4,*g.shape,2)); p=synthesis(b,co,g)
        np.testing.assert_array_equal(b[...,:2],p[...,:2]); np.testing.assert_allclose(g.down(p[...,2:]),co,atol=1e-12)
        np.testing.assert_allclose(g.parts(p[...,2:])[1],g.parts(b[...,2:])[1],atol=1e-12)

    def test_probability_and_calibration(self):
        x=np.linspace(-1,1,160)[:,None]; y=(x[:,0]>0).astype(int); model=fit_logistic(x,y,2)
        p=model.predict(x); np.testing.assert_allclose(p.sum(-1),1)
        q=binary_metrics(p[:,1],y,np.ones(len(y),bool)); self.assertAlmostEqual(q['ap'],1.); self.assertGreater(q['recall'],.99)
        score=sector_metrics(np.eye(5)[[0,0]],np.array([3,0])); self.assertEqual(score['noncalm_angle'],45)

    def test_frozen_rate_and_labels_no_future(self):
        t=ts(24); r=np.tile(np.arange(24)[:,None]%3==0,(1,2)); tr=np.arange(24)<12; ok=np.ones_like(r)
        q=base_rates(t,r,ok,tr,True); r[~tr]=~r[~tr]; np.testing.assert_array_equal(base_rates(t,r,ok,tr,True),q)

    def test_features_truncation_and_mutation(self):
        s=static(); g=grid(s); t=ts(23); x=np.random.default_rng(1).normal(size=(23,17,13,4)); p=prepare(t,x,s,g)
        x[15:]=300.; q=prepare(t[:15],x[:15],s,g)
        for k in ('hodo','tile_now','tile_history','tile_hodo','world'):
            np.testing.assert_allclose(p[k][:15],q[k],rtol=0,atol=1e-11)

    def test_one_hour_is_not_multiple_independent_events(self):
        z=np.ones((4,2,3,1)); y=np.ones((4,2,3,2)); tr=np.array([1,1,1,0],bool); lab=np.zeros(z.shape[:-1],int); lab[1]=1; lab[-1]=2
        e=fit_experts(z,y,tr,lab,3); np.testing.assert_array_equal(e.counts_hours,[2,1,0]); np.testing.assert_array_equal(e.w[:,2],0.)

    def test_null_and_benefit_integration(self):
        b=np.zeros((2,1,1,4),dtype='float32'); p=b.copy(); p[...,2:]=1; y=p.copy()
        self.assertEqual(blend(b,p,0.).tobytes(),b.tobytes()); self.assertGreater(blend_fit(b,p,y),.8); self.assertEqual(blend_fit(b,p,-y),0.)

    def test_oof_recipe_uses_no_future_labels(self):
        t=ts(24*25,'2024-03-16'); n=len(t); x=np.random.default_rng(11).normal(size=(n,3,2)); y=(x[...,0]>0).astype(int); valid=np.ones_like(y,bool)
        start=np.datetime64('2024-04-07','h'); end=np.datetime64('2024-04-11','h')
        p,_=oof(t,x,y,2,start,end,valid); y[t>=start]=0; q,_=oof(t,x,y,2,start,end,valid); np.testing.assert_array_equal(p,q)
        xx=np.array([[0.,1.],[2.,-1.],[0.,2.]]); a,b=enhance(np.eye(3),np.ones((3,2)),xx,xx[:2]); np.testing.assert_array_equal(a,np.eye(3)); self.assertTrue((b<=1).all())

    def test_load_panel_inference_calls_reader_without_labels(self):
        t=np.r_[ts(6,'2024-04-07'),ts(6,'2024-04-21')]; x=np.zeros((12,2,2,4)); p=np.ones((6,2,2,4))
        with patch.object(run,'load',return_value=(t,x,None,{})) as f,patch.object(run,'cache',side_effect=[(np.arange(6),p,p),(np.arange(6,12),p,p)]):
            *_,ids,b=run.load_panel(False); f.assert_called_once_with(labels=False); np.testing.assert_array_equal(ids,[0,3,6,9]); self.assertEqual(len(b),4)


if __name__=='__main__': unittest.main()
