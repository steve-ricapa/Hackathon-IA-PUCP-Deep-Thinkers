"""Probe explicit support gating and a truncated potential wind basis."""
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, regress, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def basis(shape, spacing):
    j,i=np.indices(shape); ny,nx=shape
    modes=sorted((a*a+b*b,a,b) for a in range(5) for b in range(5) if a+b)
    sc=[np.ones(shape)]
    vec=[np.stack((sc[0],np.zeros(shape)),-1),np.stack((np.zeros(shape),sc[0]),-1)]
    for _,a,b in modes[:7]:
        z=np.cos(np.pi*a*(j+.5)/ny)*np.cos(np.pi*b*(i+.5)/nx)
        dy,dx=np.gradient(z,*spacing)
        sc.append(z); vec.extend([np.stack((dx,dy),-1),np.stack((-dy,dx),-1)])
    sep=np.stack([np.stack((u,v),-1).ravel() for z in sc for u,v in [(z,0*z),(0*z,z)]],1)
    h=np.stack([v.ravel() for v in vec],1)
    assert all(np.linalg.matrix_rank(b)==16 for b in (sep,h))
    return np.linalg.qr(sep)[0],np.linalg.qr(h)[0]


def support(x,q,h,g):
    train=cdist(x,x,'sqeuclidean'); query=cdist(q,x,'sqeuclidean')
    train[(h[:,None]%24!=h[None,:]%24)|(np.abs(h[:,None]-h[None,:])<24)]=np.inf
    query[g[:,None]%24!=h[None,:]%24]=np.inf
    lo,hi=np.quantile(train.min(1),[.25,.90]); nearest=query.min(1)
    return (1-((nearest-lo)/max(hi-lo,1e-8)).clip(0,1))[:,None]


def main():
    d,m=inputs(); grid=Grid(d.static,9); b,hb=basis(grid.shape,grid.spacing); rows={}; timing={}
    for k in CUTS:
        tick=perf_counter(); tr,va,_,h,t0=setup(d,k); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=xp.transform((x-mu)/sd),xp.transform((q-mu)/sd); sd=x.std(0).clip(.1); x,q=x/sd,q/sd
        ridge=regress('ridge',x,y,q); krr=regress('krr',x,y,q); w=support(x,q,h[tr],h[va]);
        arms={'ridge':ridge,'krr':krr,'fixed':.5*(ridge+krr),'support':ridge+w*(krr-ridge)}
        yp=PCA(n_components=16,random_state=32,svd_solver='randomized').fit(y)
        arms['eof16']=yp.inverse_transform(regress('ridge',x,yp.transform(y),q))
        for name,mat in [('scalar16',b),('potential16',hb)]:
            # Transport geometry into the same Euclidean fine-field inner product used by design().
            v=Grid.apply(qy.T@grid.py,qx.T@grid.px,mat.T.reshape(16,*grid.shape,2))
            v=np.linalg.qr(v.reshape(16,-1).T)[0]
            ym=y.mean(0); arms[name]=regress('ridge',x,(y-ym)@v,q)@v.T+ym
        ref=reference(d,k,m); truth=d.y[va]; ss=evaluate(ref,truth)
        rows[k]={'r28':dict(sse=ss.tolist())}
        for n,coef in arms.items():
            p=off.copy(); p[...,2:]+=Grid.apply(qy,qx,coef.reshape(len(q),*grid.shape,2))*S[2:]
            v=ref.copy(); v[...,2:]+=.25*grid.parts(p[...,2:]-ref[...,2:])[0]
            for label,f in [('direct',p),('blend',v)]:
                cmp=evaluate(f,truth); c,bfine=grid.parts((f[...,2:]-truth[...,2:])/S[2:]);
                rows[k][f'{n}/{label}']=dict(sse=cmp.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(bfine).sum()),
                                              episodes={t:episodes(cmp,ss,h[va],t0,t) for t in (24,72,168)})
        timing[k]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'hybrid.json',dict(rows=rows,panel=panel,seconds=timing))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
