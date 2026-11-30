import unittest

import numpy as np
import pandas as pd

from train.shared.geo import bilinear

from .alignment import Warp, amplitude, predict as align_predict
from .assimilation import predict as lds_predict
from .baseline import EvalBatch, S
from .evaluate import combine, result
from .geometry import axes, mesh, sample, torch_warp
from .state_space import filter_forward, observable, propagate, update
from .terrain_geometry import barrier, inputs, thermal_state
from .terrain_state import START, effective, gates, predict as terrain_predict


def static(dem=None):
    return dict(wrf_lats=np.linspace(-10,-8,70),wrf_lons=np.linspace(-79,-78,35),
                gfs_lats=np.linspace(-7,-11,17),gfs_lons=np.linspace(-80,-77,13),dem=np.zeros((70,35)) if dem is None else dem)


class TestR27(unittest.TestCase):
    def test_contract_and_sse_pooling(self):
        t=pd.date_range('2024-05-05',periods=7,freq='h',tz='UTC'); y=np.zeros((7,70,35,4)); p=y.copy(); p[[0,3,6]]=np.array([1.,2.,3.])[:,None,None,None]*S
        b=EvalBatch(t,y,p,np.zeros((7,17,13,4)),static(),('2024-05-05','2024-05-19'))
        r=result({'C0':b},{'C0':p},'CONTROL'); self.assertEqual(r['pooled']['hours'],3); self.assertAlmostEqual(r['pooled']['official'],1-np.sqrt(14/3),places=13)

    def test_oracle_cannot_enter_blend(self):
        for row in (dict(kind='ORACLE',uses_eval_wrf=True),dict(kind='CAUSAL',uses_eval_wrf=True),dict(kind='CAUSAL',uses_eval_wrf=False,uses_future_gfs=True)):
            with self.assertRaises(ValueError): combine({},dict(bad={}),dict(bad=row))

    def test_orientation_linear_and_roundtrip(self):
        s=static(); x,y=axes(s); self.assertGreater(y[-1],y[0]); self.assertGreater(x[-1],x[0]); self.assertGreater(s['gfs_lats'][0],s['gfs_lats'][-1]); xy=mesh(x,y)
        f=2*s['gfs_lats'][:,None]+s['gfs_lons']; q=bilinear(f[None,...,None],s)[0,...,0]; np.testing.assert_allclose(q,2*s['wrf_lats'][:,None]+s['wrf_lons'],atol=5e-5)
        f=xy[...,0]+2*xy[...,1]; np.testing.assert_allclose(sample(f[...,None],x,y,xy)[...,0],f,atol=1e-12)
        np.testing.assert_allclose(np.diff(y),111.195*np.diff(s['wrf_lats']),atol=1e-10)

    def test_warp_bounds_gradient_and_torch(self):
        import torch
        x,y=axes(static()); pos=mesh(x,y); f=np.stack((np.sin(pos[...,0]/6),pos[...,1]/9),-1); query=pos+[1.,1.]
        np.testing.assert_allclose(sample(f,x,y,pos+[1e6,0]),np.repeat(f[:,-1:, :],len(x),axis=1),atol=1e-12)
        q,g=sample(f,x,y,query,True); t=torch.tensor(query,dtype=torch.float64,requires_grad=True); z=torch_warp(torch.tensor(f),x,y,t); z.sum().backward()
        np.testing.assert_allclose(q,z.detach().numpy(),atol=1e-12); np.testing.assert_allclose(g.sum(-2),t.grad.numpy(),atol=1e-11)
        eps=1e-5; d=(sample(f,x,y,query+[eps,0])-sample(f,x,y,query-[eps,0]))/(2*eps); np.testing.assert_allclose(d,g[...,0],atol=3e-10)

    def test_alignment_synthetic_sign_amplitude_and_jacobian(self):
        x,y=axes(static()); p=mesh(x,y); u,v=np.moveaxis(p,-1,0); a=np.exp(-(u**2+v**2)/180); b=np.exp(-(v-8)**2/150)*np.exp(-(u+3)**2/220); f=np.stack((4*a+2*b,-3.5*b+.08*u*a),-1); w=Warp(x,y); rng=np.random.default_rng(27)
        fixed=.15*np.stack((np.sin(u/3),np.cos(v/3)),-1)
        np.testing.assert_allclose(w.apply(f,np.zeros((1,2))),f,atol=1e-12)
        for km in (3.,6.,9.,15.):
            known=np.array([[km,-km/3]]); y0=w.apply(f,known)+fixed; y0+=rng.normal(0,.005,y0.shape)
            starts=[np.array([i,j]) for i in (-12.,-6.,0.,6.,12.) for j in (-6.,0.,6.)]; d=w.fit(f[None],fixed[None],y0[None],np.ones(2),starts)
            self.assertGreater(d[0,0],0); self.assertLess(d[0,1],0); self.assertLess(np.linalg.norm(d-known),5.)
            self.assertLess(np.square(w.apply(f,d)+fixed-y0).mean(),np.square(f+fixed-y0).mean()); self.assertAlmostEqual(w.jac(d).min(),1.)
        f2=f[None]*1.2+.6; np.testing.assert_allclose(amplitude(f[None],f2),f2,atol=1e-12)
        aff=Warp(x,y,'affine'); self.assertTrue((aff.jac(np.array([[1,1],[2,-1],[1,2]]))>0).all())

    def test_h1_future_invariance(self):
        x,y=axes(static()); w=Warp(x,y); rng=np.random.default_rng(2); raw=rng.normal(size=(4,17,13,4)); base=rng.normal(size=(4,70,35,4)); hours=np.array([0,1,4,5]); n=2*(raw[:,2::4,2::3].size//len(raw))+2
        st=dict(clim=np.zeros((24,70,35,2)),mu=np.zeros(n),sd=np.ones(n),beta=rng.normal(size=(n+1,2))*.01)
        q=align_predict(st,raw,hours,base,w)[0]; raw[2:]+=200.; np.testing.assert_array_equal(q[:2],align_predict(st,raw,hours,base,w)[0][:2])

    def test_geometry_shape_sign_blocking_and_solar(self):
        s=static(); x,y=axes(s); xx,yy=np.moveaxis(mesh(x,y),-1,0); n=np.ones_like(xx); wind=np.stack((n,n*0),-1)*2; dem=np.maximum(0.,600-60*np.abs(xx+12)); j=(30,21)
        a,dist=barrier(dem,x,y,wind); r,_=barrier(dem,x,y,-wind); self.assertGreater(a[j],r[j]); self.assertGreater(dist[j],0.)
        for d in [3*abs(xx),.02*(xx**2+yy**2),.02*(xx**2-yy**2)]:
            u,_=barrier(d,x,y,wind); self.assertTrue(np.isfinite(u).all()); self.assertGreater(u.max(),0.)
        z,_=barrier(dem,x,y,wind*0); np.testing.assert_array_equal(z,0)
        q=effective(START,np.zeros((2,2)),'hour'); self.assertTrue((q>0).all()); normal=np.array([[[1.]],[[3.]]]); g,f=gates(q,normal,np.full_like(normal,500),np.full_like(normal,.8),np.full_like(normal,3)); self.assertGreater(f[1,0,0],f[0,0,0]); self.assertGreater(g[0,0,0,1],g[1,0,0,1]); np.testing.assert_allclose(g.sum(-1),1)
        t=pd.to_datetime(['2024-06-01 06:00Z','2024-06-01 17:00Z']); p=inputs(np.zeros((2,17,13,4)),t,s); self.assertLess(p['forcing'][0].mean(),0); self.assertGreater(p['forcing'][1].mean(),0)

    def test_h2_causal_gaps_and_flat(self):
        s=static(); t=pd.to_datetime(['2024-06-01 00:00Z','2024-06-01 01:00Z','2024-06-01 04:00Z']); raw=np.zeros((3,17,13,4)); b=np.ones((3,70,35,4)); p,_=terrain_predict(START,raw,t,b,s); np.testing.assert_array_equal(p,b)
        vals=thermal_state(np.array([1.,0.,0.]),[0,1,4],6); self.assertAlmostEqual(vals[2]/vals[1],np.exp(-3/6))
        x,y=axes(s); s['dem']=15*abs(mesh(x,y)[...,0]); p,_=terrain_predict(START,raw,t,b,s); raw[2]+=1200; v,_=terrain_predict(START,raw,t,b,s); np.testing.assert_array_equal(p[:2],v[:2])

    def test_state_synthetic_psd_recovery_and_gaps(self):
        a=np.array([[.92,.2],[.1,.7]]); h=np.array([[1.,0.]]); q=np.eye(2)*.002; r=np.eye(1)*.001
        a3,q3=propagate(a,q,3); np.testing.assert_allclose(a3,a@a@a); np.testing.assert_allclose(q3,q+a@q@a.T+(a@a)@q@(a@a).T)
        t=np.r_[np.arange(48),np.arange(50,115)]; rng=np.random.default_rng(27); truth=[]; v=np.array([1.,-1.]); dt=np.diff(t,prepend=-1)
        for n in dt:
            f,c=propagate(a,q,n); v=f@v+rng.multivariate_normal(np.zeros(2),c); truth.append(v)
        truth=np.stack(truth); observed=truth[:,0:1]+rng.normal(0,.03,(len(t),1)); f,m,p,*_=filter_forward(a,q,h,r,observed,t,np.eye(2)); self.assertGreater(np.linalg.eigvalsh(p).min(),0.); self.assertLess(np.mean((m[:,0]-truth[:,0])**2),.003)
        f0,m0,*_=filter_forward(a,q,h,r,observed,t,np.eye(2),'no-update'); np.testing.assert_array_equal(f0,m0)
        self.assertEqual(np.linalg.matrix_rank(observable(a,h,r)),2); self.assertEqual(np.linalg.matrix_rank(observable(np.diag([.9,.8]),h,r)),1)
        before=np.array([0.,0.]); _,after,_,_=update(before,np.eye(2),h,r,np.array([1.])); np.testing.assert_allclose(after,np.diag([.001/1.001,1.]),atol=1e-14)

    def test_h3_future_invariance_and_npz(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        rng=np.random.default_rng(27); base=np.zeros((4,2,2,4)); raw=rng.normal(size=(4,1,1,2)); t=np.array([0,1,4,5]); s=dict(C=rng.normal(size=(1,16)),xmean=np.zeros(2),xscale=np.ones(2),G=np.array([[1.,0.]]),scale=np.ones(2),A=np.array([[.9,.2],[.2,.8]]),Q=np.eye(2)*.01,H=np.array([[0.,1.]]),R=np.eye(1)*.01,P0=np.eye(2))
        p=lds_predict(s,raw,t,base)[0]
        with TemporaryDirectory() as d:
            f=Path(d)/'state.npz'; np.savez_compressed(f,**s)
            with np.load(f,allow_pickle=False) as z: v=dict(z)
            np.testing.assert_array_equal(p,lds_predict(v,raw,t,base)[0]); raw[2:]+=1e4; np.testing.assert_array_equal(p[:2],lds_predict(v,raw,t,base)[0][:2])


if __name__=='__main__': unittest.main()
