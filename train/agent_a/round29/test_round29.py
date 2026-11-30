import unittest

import numpy as np
import torch

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.test_round27 import static as coordinates
from train.shared.metrics import OFFICIAL_SCALE
from .evaluate import budget, compare, evaluate, metric, official
from .fit import statistical, train
from .model import Inputs, Model, Projection, gfs_field, hourly, lag, nchw
from .run import check_oof


def static():
    s = coordinates()
    s['dem'] = np.broadcast_to(np.arange(70)[:,None],(70,35)).copy()
    return s


class TestR29(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_projection_and_orientation(self):
        s = static()
        shape = (len(s['gfs_lats']),len(s['gfs_lons']))
        src = np.broadcast_to(s['gfs_lats'][:,None,None],(*shape,4))[None]
        a = gfs_field(src,s)
        self.assertGreater(float(a[0,0,-1,0]),float(a[0,0,0,0]))
        rng = np.random.default_rng(29)
        y = rng.normal(size=(2,70,35,4))
        for km in (9,15,27):
            g = Grid(s,km)
            c, f = g.parts(y)
            np.testing.assert_allclose(g.down(c),g.down(y),atol=1e-12)
            np.testing.assert_allclose(g.down(f),0.,atol=1e-12)
            np.testing.assert_allclose(c+f,y,atol=1e-12)
            p = Projection(g)
            x = torch.as_tensor(nchw(y))
            np.testing.assert_allclose(p.down(x),nchw(g.down(y)),atol=2e-7)
            q = budget(g,nchw(y),np.zeros_like(x.numpy()))
            np.testing.assert_allclose(np.add(q['coarse'],q['fine'])+q['cross'],q['total'],atol=1e-8)

    def test_holes_and_oof_boundary(self):
        h = np.array([0,1,3,4,6])
        j, m = lag(h,1)
        np.testing.assert_array_equal(j,[0,0,2,2,4]); np.testing.assert_array_equal(m,[False,True,False,True,False])
        np.testing.assert_array_equal(lag(h,1,start=3)[0],[0,1,2,3,4])
        np.testing.assert_array_equal(lag(h,2)[0],[0,1,1,3,3])
        with self.assertRaises(ValueError): lag(h[::-1],1)

    def test_oof_guard(self):
        h = np.array([1,2,6]); z = np.zeros((3,4,8,4))
        check_oof(h,h,0,z,(8,4))
        with self.assertRaises(ValueError): check_oof(h,h,1,z,(8,4))
        with self.assertRaises(AssertionError): check_oof(h[::-1],h,0,z,(8,4))
        with self.assertRaises(ValueError): check_oof(h,h,0,z[:2],(8,4))

    def test_future_gfs_and_prefix_statistics(self):
        h = np.r_[np.arange(49),np.arange(51,59)]; rng = np.random.default_rng(29)
        x = rng.normal(size=(len(h),4,70,35)).astype('float32')
        z = x.copy(); z[52:] += 500
        state = {k:hourly(x,h%24,48) for k in ('cx','cy')}
        np.testing.assert_array_equal(hourly(z,h%24,48),state['cx'])
        a = Inputs(x,h,static(),15,state,'cpu'); b = Inputs(z,h,static(),15,state,'cpu')
        m = Model(0)
        with torch.no_grad():
            for component in (m.encoder,m.decoder): component[-1].weight.normal_(std=.1)
            j = torch.tensor([0,1,45,48,49,51]); np.testing.assert_array_equal(a.j1[j], [0,0,44,47,49,50])
            for arm in ('C','E','F'):
                p,c = a.forecast(m,j,arm)
                torch.testing.assert_close(p,b.forecast(m,j,arm)[0],rtol=0,atol=0)
                if arm != 'E': torch.testing.assert_close(a.op.down(p),c,rtol=0,atol=1e-6)

    def test_oof_past_from_same_source_only(self):
        h = np.arange(50); x = np.zeros((50,4,70,35),'float32')
        state = {k:hourly(x,h%24,48) for k in ('cx','cy')}
        a = Inputs(x,h,static(),27,state,'cpu'); m = Model(0)
        c = torch.zeros_like(a.g); c[24]=50
        block = torch.cat((torch.zeros(25),torch.ones(25)))
        with torch.no_grad():
            m.decoder[-1].weight.normal_(std=.1)
            j = torch.tensor([25,26]); p = a.forecast(m,j,'C',c,block)[0]
            c[24]+=300
            torch.testing.assert_close(a.forecast(m,j,'C',c,block)[0],p,rtol=0,atol=0)

    def test_h1_does_not_consume_gfs(self):
        h = np.arange(50); rng = np.random.default_rng(29)
        x = np.zeros((50,4,70,35),'float32'); y = rng.normal(size=x.shape).astype('float32')
        state = {'cx':hourly(x,h%24,42),'cy':hourly(y,h%24,42)}
        a = Inputs(x,h,static(),27,state,'cpu'); b = Inputs(x+500,h,static(),27,state,'cpu')
        c = a.op.down(torch.as_tensor(y)); j = torch.tensor([1,2,48,49]); m = Model(0)
        with torch.no_grad():
            m.decoder[-1].weight.normal_(std=.1)
            torch.testing.assert_close(a.decode(m.decoder,j,c[j],c[a.j1[j]],'WRF'),
                                       b.decode(m.decoder,j,c[j],c[b.j1[j]],'WRF'),rtol=0,atol=0)

    def test_matched_training_schedule_and_frozen_weights(self):
        m = Model(0)
        self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in Model(1).parameters()))
        x = torch.zeros(33,14,4,4); t = torch.ones(33,4,4,4)
        saved = [p.clone() for p in m.encoder.parameters()]
        m.encoder.requires_grad_(False)
        stat = train(m,np.arange(33),lambda j:(m.decoder(x[j]),None),t,2,.001,0)
        self.assertEqual(stat['updates'],4)
        self.assertEqual(stat['trainable'],sum(p.numel() for p in m.decoder.parameters()))
        for a,b in zip(m.encoder.parameters(),saved): torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_statistical_support_and_future_isolation(self):
        rng = np.random.default_rng(29)
        x = rng.normal(size=(36,6)); y = rng.normal(size=(26,4)).astype('float32')
        a,_ = statistical(x,y[:24],np.arange(24),np.arange(24,28)); x[27:]+=10000; y[24:]+=10000
        b,_ = statistical(x,y[:24],np.arange(24),np.arange(24,28))
        for k in a: np.testing.assert_allclose(a[k][:3],b[k][:3],atol=1e-12)

    def test_official_score_clip_then_accumulate(self):
        t = np.zeros((4,70,35,4)); p = t.copy(); p[1:,:,:,2]=OFFICIAL_SCALE[2]; p[...,0]=-9
        sse = official(p,t)
        self.assertAlmostEqual(metric(sse)['score'],1-np.sqrt(.75)/4.)
        self.assertEqual(compare(sse,sse,np.array(['w0','w0','w1','w1']))['worst_exclusion'],0.)
        with self.assertRaises(ValueError):
            evaluate(nchw(p),nchw(t),None,static(),(27,),np.ones(4,bool),p,oracle=True)


if __name__ == '__main__': unittest.main()
