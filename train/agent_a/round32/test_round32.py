import unittest

import numpy as np

from .seasonal import solar_angles, operator
from .shift import decomposition, match
from .stats import cycle, sensitivity, rfm
from .terrain import horizons, laplacian


class TestR32(unittest.TestCase):
    def test_solar_geometry(self):
        h=np.array(['2024-03-20T00','2024-03-20T12'],dtype='datetime64[h]').astype(int)
        e,_=solar_angles(h,0,0)
        self.assertLess(e[0],-1.5); self.assertGreater(e[1],1.5)

    def test_match_never_crosses_clock(self):
        j,d=match(np.array([[0.],[9.]]),np.array([[0.]]),np.array([0,3]),np.array([27]))
        np.testing.assert_array_equal(j,[1]); np.testing.assert_allclose(d,[9])

    def test_decomposition(self):
        d=decomposition(np.array([[1.],[2.]]),np.array([[3.],[4.]]),[0,1],[0,2])
        np.testing.assert_allclose(d['total'],np.add(d['support_mix'],d['within'])+d['unsupported'])

    def test_elliptic_preserves_constants(self):
        for terrain in (False,True):
            mat=laplacian(np.arange(15).reshape(3,5)*100,terrain,.3)
            np.testing.assert_allclose(mat.sum(1),0,atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(mat).min(),-1e-12)
            np.testing.assert_allclose(np.linalg.solve(np.eye(15)+mat,np.ones(15)),1)

    def test_flat_has_no_horizon(self):
        np.testing.assert_allclose(horizons(np.ones((5,6)),3000,3000),0,atol=1e-16)

    def test_zero_cycle_matches_ridge(self):
        r=np.random.default_rng(32); x=r.normal(size=(40,5)); y=r.normal(size=(40,4)); q=x[:7]
        np.testing.assert_allclose(cycle(x,y,q,0),sensitivity(x,y,q,np.eye(5)),atol=1e-12)

    def test_queries_do_not_interact(self):
        r=np.random.default_rng(32); x=r.normal(size=(40,5)); y=r.normal(size=(40,2)); q=x[:7]; s=x[:,:2]
        for f in (lambda a: rfm(x,y,a,True),lambda a: operator(x,y,a,s,np.ones((len(a),2)),True)):
            np.testing.assert_allclose(f(q)[:1],f(q[:1]),atol=1e-12)


if __name__=='__main__':
    unittest.main()
