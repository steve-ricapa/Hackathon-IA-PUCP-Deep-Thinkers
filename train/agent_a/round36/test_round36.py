import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from train.agent_a.round35.tests.test_round35 import static,grid
from train.agent_a.round35.diagnostics import synthesis,UV
from .rotations import projector,complexify,vector,relative,moments,Objective


class R36(unittest.TestCase):
    def test_modes_and_nested_cosines(self):
        p=projector((23,12),32); np.testing.assert_allclose(p.T@p/len(p),np.eye(32),atol=1e-12)
        np.testing.assert_array_equal(projector((23,12),8),p[:,:8]); q=projector((23,12),32,'tiles')
        np.testing.assert_allclose(q.T@q/len(q),np.eye(32),atol=1e-12)

    def test_relative_frame_is_invertible_and_calm_is_finite(self):
        z=np.array([2+3j, -2-1j]); a=np.array([5j,0]); m,f=relative(z,a)
        np.testing.assert_array_equal(m*f,z); self.assertEqual(f[1],1)
        p,u=moments(np.array([0,.5j])); np.testing.assert_array_equal(p*u,[0,.5j]); self.assertEqual(p[0],0)

    def test_gradient_and_equivalent_sse(self):
        s=static(); g=grid(s); rng=np.random.default_rng(36)
        b=rng.normal(size=(1,70,35,4)); y=rng.normal(size=(1,70,35,2)); opt=Objective(b[...,2:],y,g); a=projector(g.shape,4); c=np.array([.2,-.3,.1,.5])
        f,grad=opt.one(0,a,c); h=1e-5; fd=np.array([(opt.one(0,a,c+h*e)[0]-opt.one(0,a,c-h*e)[0])/(2*h) for e in np.eye(4)])
        np.testing.assert_allclose(grad,fd,rtol=1e-7,atol=1e-7)
        coarse=opt.apply(a,c[None]); p=synthesis(b,coarse,g)
        dd=np.sum(((p[...,2:]-y)/UV)**2)-np.sum(((b[...,2:]-y)/UV)**2)
        self.assertAlmostEqual(f,dd,places=10)
        np.testing.assert_allclose(np.abs(complexify(coarse)),np.abs(opt.b),atol=1e-12)
        np.testing.assert_allclose(g.parts(b[...,2:])[1],g.parts(p[...,2:])[1],atol=1e-12)

    def test_known_global_rotation_recovered(self):
        s=static(); g=grid(s); c=np.broadcast_to([2.,-3.],(2,*g.shape,2)); b=g.up(c); y=g.up(vector(complexify(c)*np.exp(0.65j)))
        a=projector(g.shape,1); opt=Objective(b,y,g); p,_=opt.solve(a)
        np.testing.assert_allclose(opt.apply(a,p),g.down(y),atol=2e-5)

    def test_history_does_not_request_X_and_rejects_bad_boundary(self):
        from unittest.mock import patch
        from .data import historical
        with TemporaryDirectory() as root:
            x=Path(root); t=np.full(2935,'2024061523',dtype='<U10'); np.savez(x/'train.npz',times=t)
            actual=ZipFile.open; names=[]
            def opened(z,n,*a,**kw): names.append(n); return actual(z,n,*a,**kw)
            with patch.object(ZipFile,'open',opened),self.assertRaisesRegex(ValueError,'C2 boundary'):
                list(historical(x))
            self.assertEqual(names,['times.npy'])


if __name__=='__main__': unittest.main()
