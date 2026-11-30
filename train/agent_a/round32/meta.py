"""Analytic forward meta-learning of a common ridge prior center."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def posterior(x,y,q):
    xm,ym=x.mean(0),y.mean(0); x=x-xm; q=q-xm; y=y-ym
    eye=np.eye(x.shape[1]); lam=.15*len(x); cov=cho_factor(x.T@x+lam*eye)
    return q@cho_solve(cov,x.T@y)+ym, q@cho_solve(cov,lam*eye)


def priors(x,y,h):
    folds=np.array_split(np.arange(len(h)),6); design=[]; target=[]; sources=[]
    for j in (2,3,4,5):
        v=folds[j]; tr=np.flatnonzero(h<h[v[0]]-24)
        pred,push=posterior(x[tr],y[tr],x[v]); design.append(push); target.append(y[v]-pred); sources.extend(tr)
    a,b=np.concatenate(design),np.concatenate(target)
    B=cho_solve(cho_factor(a.T@a+.02*len(a)*np.eye(x.shape[1])),a.T@b)
    tr=np.unique(sources); u=x[tr]-x[tr].mean(0); v=y[tr]-y[tr].mean(0)
    erm=cho_solve(cho_factor(u.T@u+.15*len(u)*np.eye(x.shape[1])),u.T@v)
    return B,erm


def main():
    d,m=inputs(); grid=Grid(d.static,9); rows={}; cost={}
    for k in CUTS:
        tick=perf_counter(); tr,va,_,h,t0=setup(d,k)
        # Fit preprocessing including hourly climates before all meta-validation blocks.
        n=len(tr)//3; repr_tr=tr[:n]; merged=np.r_[tr,va]
        x,y,q,off,qy,qx=design(d,grid,repr_tr,merged,h)
        own=(d.y[tr]-off[:len(tr)])/S
        ys=Grid.apply(qy.T@grid.py,qx.T@grid.px,grid.down(own[...,2:])).reshape(len(tr),-1)
        np.testing.assert_allclose(y,ys[:n],atol=1e-12,rtol=1e-10)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        yp=PCA(n_components=4,random_state=32,svd_solver='randomized').fit(y)
        zp=xp.transform((q-mu)/sd)/xp.explained_variance_.clip(.01)**.5
        x,q,y=zp[:len(tr)],zp[len(tr):],yp.transform(ys)
        b,erm=priors(x,y,h[tr]); pred,push=posterior(x,y,q)
        ref=reference(d,k,m); yva=d.y[va]; base=evaluate(ref,yva)
        rows[k]={'r28':dict(sse=base.tolist())}
        for name,co in [('zero',pred),('erm',pred+push@erm),('meta',pred+push@b)]:
            field=off[len(tr):].copy(); field[...,2:]+=Grid.apply(qy,qx,yp.inverse_transform(co).reshape(len(q),*grid.shape,2))*S[2:]
            mix=ref.copy(); mix[...,2:]+=.25*grid.parts(field[...,2:]-ref[...,2:])[0]
            for label,p in [('direct',field),('blend',mix)]:
                ss=evaluate(p,yva); c,f=grid.parts((p[...,2:]-yva[...,2:])/S[2:]);
                rows[k][f'{name}/{label}']=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                               episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
        cost[k]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'meta.json',dict(rows=rows,panel=panel,seconds=cost))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
