import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from train.agent_a.round33.geo import Mesh, rotate
from .. import thermal
from ..diagnostics import amplitude_direction, grad, cross
from ..hybrid import apply, fit, combine
from ..phase import cycle, design, exact_index, harmonic, lag_state, tendencies
from ..regional_flow import ridge_fit, ridge_predict
from ..solar_geometry import civil, solar, intervals, illumination
from ..campaign import validation


class R34(unittest.TestCase):
    def test_civil_utc_and_date_change(self):
        self.assertEqual(civil('2024-04-21T21:00').isoformat(),'2024-04-21T16:00:00-05:00')
        p=civil('2024-05-01T03:30'); self.assertEqual(p.isoformat(),'2024-04-30T22:30:00-05:00')
        self.assertEqual(p.astimezone(dt.timezone.utc).isoformat(),'2024-05-01T03:30:00+00:00')

    def test_sun(self):
        t=['2024-03-20T06','2024-03-20T12','2024-03-20T18','2024-03-20T00']
        sv,h,e,a=solar(t,0.,0.)
        np.testing.assert_allclose(np.linalg.norm(sv,axis=-1),1.)
        self.assertTrue(89>e[1]>87 and e[3]<-87 and 89<a[0]<91 and 269<a[2]<271)
        self.assertEqual(int(sum(np.sum(x) for x in intervals(h,e).values())),len(t))
        s,h,e,a=solar(['2024-04-21T21'], -9., -78.)
        self.assertTrue(15.7<h.item()<16 and e.item()>0 and s[0,0]<0)

    def test_terrain_en_projection_and_light(self):
        la=np.array([-9.1,-9.,-8.9]); lo=np.array([-78.1,-78.,-77.9]); z=np.broadcast_to(np.arange(3)*100,(3,3))
        slope=grad(z,la,lo); self.assertTrue((slope[...,0]>0).all()); np.testing.assert_array_equal(slope[...,1],0)
        unit=slope/np.linalg.norm(slope,axis=-1,keepdims=True); np.testing.assert_array_equal(np.sum(unit*cross(unit),-1),0)
        east=np.array([.8,0,.6]); west=np.array([-.8,0,.6]); self.assertTrue((illumination(west,slope)>illumination(east,slope)).all())
        np.testing.assert_allclose(rotate(rotate(unit,.5),-.5),unit,atol=1e-15)

    def test_config_is_closed(self):
        t='2024-04-21T03'; o=thermal.options(t,thermal=True,temp=283.,cloud=1.)
        self.assertEqual((o['day'],o['hour'],o['uni_cloud_cover'],o['air_temp_units'],o['time_zone']),(20,22,1.,'K','America/Lima'))
        self.assertNotIn('alpha_stability',thermal.options(t,stable=True)); self.assertEqual(thermal.options(t,stable=True,alpha=1.)['alpha_stability'],1)
        self.assertNotIn('time_zone',thermal.options(t,stable=True,alpha=1.))
        for kw in (dict(stable=True,alpha=0),dict(stable=True,alpha=5.001),dict(stable=True,alpha=np.nan),dict(alpha=1),dict(cloud=-1),dict(cloud=1.001),dict(thermal=True,temp=10)):
            with self.subTest(kw=kw),self.assertRaises(ValueError): thermal.options(t,**kw)

    def test_independent_cache_keys(self):
        m=Mesh(32718,300000,8800000,3000,(3,4)); d=np.ones(m.shape); uv=np.zeros((*m.halo().shape,2)); t=np.datetime64('2024-04-21T21')
        e=thermal.Engine.__new__(thermal.Engine); e.source='test'; e.exe=Path('fake'); e.sha='testexe'; e.zones='testzones'
        src=np.ones((*m.shape,2)); flags=(dict(),dict(stable=True,alpha=1.),dict(stable=True),dict(thermal=True,temp=283.),dict(thermal=True,temp=283.,cloud=1.),dict(thermal=True,temp=286.))
        with tempfile.TemporaryDirectory() as tmp, patch.object(thermal,'ROOT',Path(tmp)), patch.object(thermal.wn,'ROOT',Path(tmp)/'archive'), \
                patch.object(thermal.wn,'raster'),patch.object(thermal.wn,'execute',return_value=1.) as run,patch.object(thermal.wn,'read_pair',return_value=src):
            for f in flags: self.assertFalse(e.simulate(m,d,uv,t,**f)[2])
            self.assertEqual(run.call_count,len(flags)); self.assertTrue(e.simulate(m,d,uv,t,**flags[-1])[2]); self.assertEqual(run.call_count,len(flags))
            self.assertFalse(e.simulate(m,d+1,uv,t,**flags[-1])[2]); self.assertFalse(e.simulate(m,d,uv+1,t,**flags[-1])[2])
            with self.assertRaises(FileNotFoundError): e.simulate(m,d,uv,t,legacy=True)
            self.assertFalse((Path(tmp)/'archive').exists())

    def test_ablation_and_euclidean_identity(self):
        z=np.arange(24,dtype=float).reshape(4,3,2); np.testing.assert_array_equal(thermal.factorial(z).sum(0),z[3]-z[0]);
        a,b,m,ang,v,d=amplitude_direction(np.array([[1.,0.],[0.,0.],[-2.,0.]]),np.array([[0.,1.],[1.,0.],[2.,0.]]));
        np.testing.assert_array_equal(m,[True,False,True]); np.testing.assert_array_equal(ang[m],[90,180]); np.testing.assert_array_equal(v+d,[2,1,16])
        p=np.array([[3.78,5.47]],dtype=np.float32); y=p.astype(float)+.00013
        *_,v,d=amplitude_direction(p,y); np.testing.assert_allclose(v+d,2*.00013**2,rtol=1e-6)

    def test_harmonic_and_phase_rotation(self):
        t=np.datetime64('2024-04-08T00','h')+np.arange(168).astype('timedelta64[h]'); k=np.array([[.4,-.6],[1.,2.],[2.,.5],[0.,-.5],[.2,.3]])
        y=k[0]+design(t)@k[1:]; p=harmonic(t,y)
        np.testing.assert_allclose(p,k,atol=1e-14)
        np.testing.assert_allclose(cycle(t,p,2),cycle(t+np.timedelta64(2,'h'),p),atol=1e-14)
        fd=(cycle(t,p,.00001)-cycle(t,p,-.00001))/.00002
        np.testing.assert_allclose(fd,cycle(t,p,derivative=True),atol=1e-9)

    def test_missing_and_future(self):
        t=np.array(['2024-04-08T00','2024-04-08T01','2024-04-08T04','2024-04-08T05'],dtype='datetime64[h]'); v=np.array([0.,2,4,11])
        np.testing.assert_array_equal(exact_index(t,t,1),[-1,0,-1,2]); d,m=tendencies(t,v,1)
        np.testing.assert_array_equal(d,[0,2,0,7]); np.testing.assert_array_equal(m,[0,1,0,1]);
        self.assertEqual(lag_state(t,v,4)[2],4); np.testing.assert_array_equal(lag_state(t,v,4)[:3],lag_state(t[:3],v[:3],4))
        with self.assertRaises(ValueError): exact_index(t,t,-1)
        with self.assertRaises(ValueError): exact_index(t[[0,0]],t,1)

    def test_prefit_cut_and_prediction_only(self):
        t=np.array(['2024-04-12T23','2024-04-13T00','2024-04-14T00','2024-04-19T21','2024-04-20T00','2024-04-21T00'],dtype='datetime64[h]'); tr,te,early,late=validation(t)
        np.testing.assert_array_equal(tr,[1,1,1,1,0,0]); np.testing.assert_array_equal(te,[0,0,0,0,0,1]); self.assertFalse(np.any(late&early))
        a=np.ones((6,1,1,2)); r=2*a; w=fit([a[tr]],r[tr]); r[te]=9999
        np.testing.assert_array_equal(w,fit([a[tr]],r[tr])); np.testing.assert_array_equal(combine([a[te]],w),combine([a[te]],w))
        b=np.array([[[[-0.,2,3,4]]]],dtype=np.float32); p=apply(b,np.zeros_like(b[...,2:])); self.assertEqual(p.tobytes(),b.tobytes())
        np.testing.assert_array_equal(apply(b,np.ones_like(b[...,2:]))[...,:2],b[...,:2]);
        x=np.arange(6.)[:,None]; z=ridge_fit(x[tr],r[tr],np.array([[[[1.,0.]]]]));
        q=ridge_predict(x[te],np.array([[[[1.,0.]]]]),z); self.assertEqual(q.shape,(1,1,1,2))


@unittest.skipUnless(thermal.wn.EXE.exists(),'WindNinja binary not present')
class R34Binary(unittest.TestCase):
    def test_slope_smoke_sign_and_neutral(self):
        import json
        p=thermal.ROOT/'smoke.json'
        if not p.exists(): self.skipTest('Run physical smoke first')
        a=json.loads(p.read_text()); self.assertEqual(a['stable_rms']['1.0'],0.)
        self.assertTrue(all(x['rms']==0. for x in a['flat']))
        self.assertTrue(all(x['east']>.05 for x in a['slope'][:3])); self.assertLess(a['slope'][3]['east'],-.05)
        self.assertGreater(a['opposite'][1]['west_half_e'],0); self.assertLess(a['opposite'][1]['east_half_e'],0)
        self.assertLess(a['opposite'][3]['west_half_e'],0); self.assertGreater(a['opposite'][3]['east_half_e'],0)


if __name__=='__main__': unittest.main()
