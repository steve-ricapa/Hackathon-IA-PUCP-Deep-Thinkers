"""Short E0/E1 screen for functional coefficients and partial stationarity."""
import argparse
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def calendar(days, lo, hi, extend):
    t = ((days-lo)/max(hi-lo, 1)).clip(0, 1.25 if extend else 1)
    return np.column_stack((t-.5, np.square(np.maximum(t-.5,0))-np.square(np.maximum(t-1,0))))


def fit(x,y,q):
    mu, ym=x.mean(0),y.mean(0)
    x,y,q=x-mu,y-ym,q-mu
    n=len(x); gram=x.T@x/n
    penalty=np.eye(x.shape[1])*.1
    rhs=x.T@y/n
    return q@solve(gram+penalty,rhs,assume_a='pos')+ym


def stable_state(x, s):
    """Stable linear operator plus bounded nonlinear meteorological response."""
    return np.c_[x, .35*s, .2*np.tanh(x)*s[:,None]]


def smoke():
    h=np.arange(12)
    a=calendar(h,0,8,False); b=calendar(h,0,8,True)
    np.testing.assert_allclose(a[:9],b[:9]); np.testing.assert_allclose(b[-1],b[-2])
    r=np.random.default_rng(32); x=r.normal(size=(40,4)); y=r.normal(size=(40,8)); q=x[:4]
    np.testing.assert_allclose(fit(x,y,q)[0],fit(x,y,q[:1])[0],atol=1e-12)
    assert np.isfinite(fit(x,y,q)).all()
    s=np.linspace(-1,1,len(x))
    np.testing.assert_allclose(stable_state(x,s)[:1],stable_state(x[:1],s[:1]),atol=1e-12)


def main(b05=False):
    smoke(); start=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows={}; seconds={}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        pc=PCA(n_components=24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=[pc.transform((v-mu)/sd)/pc.explained_variance_.clip(.01)**.5 for v in (x,q)]
        w=np.hypot(d.x[...,2],d.x[...,3]).mean((1,2)); med=np.median(w[tr]); scale=max(w[tr].std(),.01)
        s=np.tanh((w-med)/scale)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth)
        rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}

        def record(name,a,b):
            tick=perf_counter(); z=fit(a,y,b)
            f=ref.astype(float); p=off[...,2:]+Grid.apply(qy,qx,z.reshape(len(va),*grid.shape,2))*S[2:]
            f[...,2:]+=.25*grid.parts(p-f[...,2:])[0]
            ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick

        a=calendar(h[tr],h[tr[0]],h[tr[-1]],False)
        if b05:
            b=calendar(h[va],h[tr[0]],h[tr[-1]],False)
            z,u=stable_state(x,s[tr]),stable_state(q,s[va])
            record('B05-state',z,u)
            record('B05-partial',np.c_[z,.35*a],np.c_[u,.35*b])
        else:
            record('B10-additive',np.c_[x,s[tr]],np.c_[q,s[va]])
            record('B10-functional',np.c_[x,s[tr],x*.35*s[tr,None]],np.c_[q,s[va],q*.35*s[va,None]])
            ta=np.c_[x,a,(x[...,None]*a[:,None,:]*.35).reshape(len(x),-1)]
            for kind,extend in [('clamp',False),('extend',True)]:
                b=calendar(h[va],h[tr[0]],h[tr[-1]],extend)
                record('B12-'+kind,ta,np.c_[q,b,(q[...,None]*b[:,None,:]*.35).reshape(len(q),-1)])
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/('b05.json' if b05 else 'continuation8.json'),dict(rows=rows,panel=p,seconds=seconds,started=start,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in p.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b05',action='store_true',help='run only the B05 partial stationarity contrast')
    main(parser.parse_args().b05)
