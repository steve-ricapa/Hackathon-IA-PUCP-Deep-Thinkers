import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio

from .geo import Mesh,components,speed_dir,rotate,official_mesh
from .hybrid import fit,apply
from .response_operator import basis
from .wind_library import predict,response
from .windninja_cli import read_pair,raster,execute


def static():
    return dict(gfs_lats=np.linspace(-7,-11,17),gfs_lons=np.linspace(-81,-74,13),
                wrf_lats=np.linspace(-10,-8,70),wrf_lons=np.linspace(-79.6,-78.6,35),dem=np.full((70,35),1000.))


class TestR33(unittest.TestCase):
    def test_cardinals_and_calm(self):
        np.testing.assert_allclose(components(1,np.arange(0,360,90)),[[0,-1],[-1,0],[0,1],[1,0]],atol=1e-15)
        self.assertEqual(speed_dir(np.zeros(2)),(0.,0.))
        uv=np.random.default_rng(33).normal(size=(6,4,2))
        np.testing.assert_allclose(components(*speed_dir(uv)),uv,atol=2e-15)

    def test_angle_wrap(self):
        bank=components(1,np.arange(0,360,30))[:,None,None,:]
        for th in (359.99,.01):
            np.testing.assert_allclose(predict(components(2,np.array([[th]])),bank,True),[[[0,-2]]],atol=.001)
        np.testing.assert_array_equal(predict(np.zeros((1,1,2)),bank),0.)
        self.assertTrue(np.isfinite(response(np.zeros((12,3,3,2)),3000,9000)).all())

    def test_library_floor_differs_from_nearest(self):
        bank=np.broadcast_to(np.arange(12)[:,None,None,None],(12,1,4,2))
        uv=components(1.,np.array([[29.,31.,359.,1.]]))
        np.testing.assert_allclose(predict(uv,bank,sector_floor=True)[...,0],[[0,1,11,0]])
        np.testing.assert_allclose(predict(uv,bank)[...,0],[[1,1,0,0]])

    def test_north_axis_and_rotation(self):
        s=static(); m,dem,_=official_mesh(s)
        lon,lat=m.ll(); np.testing.assert_allclose(dem,1000.)
        x,y=m.project(lon,lat); np.testing.assert_allclose([x,y],m.xy(),atol=1e-7,rtol=0)
        a=np.stack(np.meshgrid(s['gfs_lons'],s['gfs_lats']),-1)
        np.testing.assert_allclose(rotate(m.gfs(a,s),-m.gamma(lon,lat)),np.stack((lon,lat),-1),atol=1e-10)
        lo,la=np.meshgrid(s['wrf_lons'],s['wrf_lats']); field=m.wrf(rotate(np.broadcast_to([2,3],(*m.shape,2)),m.gamma(lon,lat)),s)
        np.testing.assert_allclose(field,np.broadcast_to([2,3],(*lo.shape,2)),atol=.0001)

    def test_raster_centers_and_invalid(self):
        m=Mesh(32718,420000,9000000,3000,(12,8)); z=np.arange(96.).reshape(m.shape)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);
            for j in ('u','v'): raster(d/f'wind_{j}.asc',m,z)
            np.testing.assert_array_equal(read_pair(d,m),np.stack([z,z],-1))
            with rasterio.open(d/'wind_u.asc') as f:
                self.assertEqual(f.xy(0,0),(m.x0+1500,m.y1-1500))
            with self.assertRaises(ValueError): raster(d/'bad.asc',m,z*np.nan)

    def test_process_failure_and_offline_environment(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            with patch('train.agent_a.round33.windninja_cli.subprocess.run') as mock:
                mock.return_value.returncode=3
                with self.assertRaises(RuntimeError): execute(d/'exe',d/'cfg',d,1.)
                kw=mock.call_args.kwargs
                self.assertEqual(kw['env']['PROJ_NETWORK'],'OFF')
                self.assertTrue(kw['env']['GDAL_HTTP_PROXY'].endswith(':65536'))
                self.assertNotIn('shell',kw)

    def test_calibration_independent_queries(self):
        x=np.random.default_rng(33).normal(size=(4,7,6,2)); b=np.ones_like(x)
        c=fit(x,.5*x,'matrix',0.)
        np.testing.assert_allclose(apply(b,x,c),b+.5*x)
        np.testing.assert_array_equal(apply(b,x,np.zeros((2,2))),b)
        np.testing.assert_allclose(apply(b[:1],x[:1],c),apply(b,x,c)[:1])

    def test_reduced_basis(self):
        m=Mesh(32718,420000,9000000,3000,(12,8)); b=basis(m).reshape(12,-1)
        np.testing.assert_allclose(b@b.T/np.prod(m.shape),np.eye(12),atol=1e-12)

    def test_orthogonal_coarsening(self):
        try:
            from train.agent_a.round16.operators import Grid
        except ModuleNotFoundError as exc:
            if exc.name not in ('train.agent_a.round16','train.agent_a.round16.operators'):
                raise
            self.skipTest('Historical R16 D/P is not part of the standalone physics path')
        z=np.random.default_rng(33).normal(size=(2,70,35,2))
        for km in (9,15,27):
            with self.subTest(km=km):
                g=Grid(static(),km); c,f=g.parts(z)
                np.testing.assert_allclose(g.down(f),0,atol=1e-12)
                np.testing.assert_allclose(c+f,z,atol=1e-12)
                np.testing.assert_allclose(np.sum((c*c+f*f)*g.area[...,None]),np.sum(z*z*g.area[...,None]),rtol=1e-12)
