"""C07: shortest-path geometry with a matched flat-cost graph."""
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .terrain import local_fit


def weights(dem, spacing, terrain):
    ids=np.arange(dem.size).reshape(dem.shape); dy,dx=spacing
    pairs=[(ids[:,:-1],ids[:,1:],dx),(ids[:-1],ids[1:],dy),
           (ids[:-1,:-1],ids[1:,1:],np.hypot(dx,dy)),(ids[1:,:-1],ids[:-1,1:],np.hypot(dx,dy))]
    a,b,w=[],[],[]
    for i,j,d in pairs:
        i,j=i.ravel(),j.ravel(); a.extend(i); b.extend(j)
        v=np.ones(len(i));
        if terrain: v+=np.abs(dem.flat[i]-dem.flat[j])/500
        w.extend(v*d)
    graph=coo_matrix((w,(a,b)),shape=(dem.size,dem.size)).tocsr()
    dist=shortest_path(graph,directed=False,method='D'); p=np.exp(-dist/18)
    return p/p.sum(1,keepdims=True)


def main():
    d,m=inputs(); grid=Grid(d.static,9); dem=grid.down(d.static['dem'][None,...,None])[0,...,0]
    w={n:weights(dem,grid.spacing,t) for n,t in [('flat',False),('topo',True)]}
    rows={}; times={}
    for cut in CUTS:
        start=perf_counter(); tr,va,_,h,t0=setup(d,cut); ids=np.r_[tr,va]; n=len(tr); clock=h[ids]%24
        raw=bilinear(d.x[ids],d.static).astype(float)/S
        cr=grid.down(raw).reshape(len(ids),-1,4)
        truth=d.y[tr].astype(float)/S; vy=d.y[va]; ref=reference(d,cut,m); base=evaluate(ref,vy)
        cy=np.stack([truth[clock[:n]==k].mean(0) for k in range(24)])
        yt=grid.down(truth-cy[clock[:n]]).reshape(n,-1,4)[...,2:]
        rows[cut]={'r28':dict(sse=base.tolist())}
        for name in ('raw','flat','topo'):
            src=cr if name=='raw' else w[name]@cr
            mu=np.stack([src[:n][clock[:n]==k].mean(0) for k in range(24)])
            z=src-mu[clock]
            pred=local_fit(z[:n],yt,z[n:],[0,1,2,3]).reshape(len(va),*grid.shape,2)
            p=ref.copy(); direct=cy[clock[n:],...,2:]+grid.up(pred)
            p[...,2:]+=.25*grid.parts(direct*S[2:]-ref[...,2:])[0]
            ss=evaluate(p,vy); c,f=grid.parts((p[...,2:]-vy[...,2:])/S[2:]);
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                  episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
        times[cut]=perf_counter()-start
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'geodesic.json',dict(rows=rows,panel=p,seconds=times))
    print({n:round(v['score'],6) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
