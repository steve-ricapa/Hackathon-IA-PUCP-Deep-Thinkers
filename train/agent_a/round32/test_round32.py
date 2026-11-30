import unittest
from unittest.mock import patch

import numpy as np
import torch

from .seasonal import solar_angles, operator
from .shift import decomposition, match
from .stats import cycle, sensitivity, rfm
from .terrain import horizons, laplacian
from .graph import Transport
from .matched import pairs
from .meta import posterior
from .transport import sample, es
from .humidity import features
from .controlled import Dynamics, windows
from .geodesic import weights
from . import continuation, continuation2, continuation3, continuation4, continuation5, continuation6, continuation7, continuation8
from . import bayes2, distribution2, geometry2, hybrids2, operators2, robust2, structure2, tabicl_adapt, transfer2


class TestR32(unittest.TestCase):
    def test_second_geometry_batch(self):
        geometry2.smoke()

    def test_conditional_distribution_batch(self):
        distribution2.smoke()

    def test_adaptive_operator_batch(self):
        operators2.smoke()

    def test_transfer_and_structure_batch(self):
        transfer2.smoke()

    def test_bayesian_stumps_and_latent_gp(self):
        bayes2.smoke()

    def test_robust_objective_batch(self):
        robust2.smoke()

    def test_hybrid_spatial_batch(self):
        hybrids2.smoke()

    def test_vector_basis_frame_and_bootstrap(self):
        structure2.smoke()

    def test_tabicl_purged_inner_split(self):
        h=np.arange(300); a,v=tabicl_adapt.split(h,h)
        self.assertEqual((len(a),len(v)),(144,40))
        self.assertGreater(h[v[0]]-h[a[-1]],24)

    def test_resumed_spatial_and_temporal_smoke(self):
        continuation.smoke()

    def test_resumed_neural_and_grouped_smoke(self):
        continuation2.smoke()

    def test_resumed_geometric_and_statistical_smoke(self):
        continuation3.smoke()

    def test_resumed_thermal_and_regularization_smoke(self):
        continuation4.smoke()

    def test_resumed_auxiliary_and_latent_smoke(self):
        continuation5.smoke()

    def test_resumed_diagnostic_smoke(self):
        continuation6.smoke()

    def test_resumed_spatial_attention_and_projection_smoke(self):
        continuation7.smoke()

    def test_functional_coefficients_and_calendar_extension(self):
        continuation8.smoke()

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

    def test_graph_gate_initial_control_and_finite_output(self):
        w=np.full((3,4),.25); delta=np.zeros((3,4,2)); loc=np.zeros((3,3))
        a=Transport(w,delta,loc,False); b=Transport(w,delta,loc,True)
        with torch.no_grad():
            a.gate.weight.zero_(); a.gate.bias.zero_(); b.load_state_dict(a.state_dict())
            x=torch.rand(2,3,4,4); clock=torch.rand(2,3)
            out=b(x,clock)
            self.assertEqual(tuple(out.shape),(2,3,4))
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(a(x,clock),out)
            torch.testing.assert_close(out[:1],b(x[:1],clock[:1]))

    def test_matching_blocks_donors_under_24h(self):
        j,d,_=pairs(np.array([[0.],[1.]]),np.array([[0.]]),np.array([48,24]),np.array([48]),24)
        np.testing.assert_array_equal(j,[1]); np.testing.assert_allclose(d,[1])

    def test_meta_prior_transport_identity(self):
        r=np.random.default_rng(32); x=r.normal(size=(40,5)); y=r.normal(size=(40,2)); q=x[:8]; b=r.normal(size=(5,2))
        pred,push=posterior(x,y,q)
        centered_prediction,_=posterior(x,y-(x-x.mean(0))@b,q)
        np.testing.assert_allclose(pred+push@b,centered_prediction+(q-x.mean(0))@b,atol=1e-12)

    def test_flow_moves_east_and_cannot_wrap(self):
        z=np.broadcast_to(np.arange(5,dtype=float)[None,:,None],(4,5,1)); w=np.zeros((4,5,2)); w[...,0]=1
        np.testing.assert_allclose(sample(z,w,3600,3600)[0,:,0],[0,0,1,2,3])
        self.assertAlmostEqual(es(273.15),6.112)

    def test_causal_humidity_features_are_prefix_invariant(self):
        x=np.arange(32.).reshape(8,1,1,4); h=np.array([1,2,3,4,13,22,37,39]); static={'wrf_lats':np.array([-8.]),'wrf_lons':np.array([-78.])}
        with patch('train.agent_a.round32.humidity.bilinear',side_effect=lambda z,_:z):
            np.testing.assert_allclose(features(x,h,static)[:5],features(x[:5],h[:5],static))

    def test_trajectory_does_not_use_future_and_handles_gaps(self):
        x=np.arange(10*16,dtype=float).reshape(10,16); h=np.r_[np.arange(5),np.arange(8,13)]
        a,b=windows(x,h,[0,5]); self.assertEqual(b[1,-1],4)
        c,d=windows(x[:6],h[:6],[0,5]); np.testing.assert_array_equal(a,c); np.testing.assert_array_equal(b,d)
        for mode in (False,True):
            out=Dynamics(mode)(torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32))
            self.assertTrue(torch.isfinite(out).all()); self.assertEqual(tuple(out.shape),(2,4))

    def test_geodesic_rows_preserve_flat_constants(self):
        dem=np.zeros((4,5)); a,b=[weights(dem,(9,9),terrain) for terrain in (False,True)]
        np.testing.assert_allclose(a.sum(1),1); np.testing.assert_allclose(a,b)


if __name__=='__main__':
    unittest.main()
