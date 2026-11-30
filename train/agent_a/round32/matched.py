"""Sensitivity of descriptive same-clock matches to overlap and donor reuse."""
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import write
from train.agent_a.round31.pilot import design, setup
from .common import ROOT, inputs


def pairs(x,q,h,g,min_hours):
    dist=cdist(q,x,'sqeuclidean')/x.shape[1]
    dist[(g[:,None]%24!=h[None,:]%24)|(g[:,None]-h[None,:]<min_hours)]=np.inf
    j=dist.argmin(1); rec=dist.argmin(0)[j]==np.arange(len(q))
    return j,np.sqrt(dist[np.arange(len(q)),j]),rec


def describe(res,h,j,ok):
    n=int(ok.sum())
    if not n: return {'n':0}
    _,counts=np.unique(j[ok],return_counts=True)
    b=(h[ok]-h[0])//168; z=res[ok]
    return dict(n=n,effective_donors=float(n*n/(counts@counts)),mean=z.mean(0).tolist(),sd=z.std(0).tolist(),
                weeks={int(i):{'n':int((b==i).sum()),'mean':z[b==i].mean(0).tolist()} for i in np.unique(b)})


def main():
    tick=perf_counter(); d,_=inputs(); grid=Grid(d.static,9)
    tr,_,_,h,_=setup(d,'P0'); _,_,q,off,_,_=design(d,grid,tr,np.arange(len(h)),h)
    mu,sd=q[tr].mean(0),q[tr].std(0).clip(.03)
    pca=PCA(n_components=12,random_state=32,svd_solver='randomized').fit((q[tr]-mu)/sd)
    z=pca.transform((q-mu)/sd)/pca.explained_variance_.clip(.1)**.5
    r=(d.y-off).mean((1,2)); a=tr[h[tr]%3==0]; mid=len(a)//2
    _,dis,_=pairs(z[a[:mid]],z[a[mid:]],h[a[:mid]],h[a[mid:]],24)
    cal=float(np.quantile(dis[np.isfinite(dis)],.5)); rows={}
    for src in ('P0','E0','E1'):
        _,b,*_=setup(d,src); split=(len(b)+1)//2
        for tar in ('P0','E0','E1'):
            _,c,*_=setup(d,tar)
            if src==tar: x,v=b[:split],b[split:]
            elif h[b[-1]]<h[c[0]]: x,v=b,c
            else: continue
            j,ds,rec=pairs(z[x],z[v],h[x],h[v],24); res=r[v]-r[x[j]]
            rows[f'{src}->{tar}']={name:describe(res,h[v],j,mask) for name,mask in
                                  [('all',np.isfinite(ds)),('strict',ds<=cal),('reciprocal',rec&(ds<=cal))]}
    write(ROOT/'matched.json',dict(rows=rows,caliper=cal,seconds=perf_counter()-tick))
    print(round(cal,3),{k:(v['strict']['n'],v['reciprocal']['n']) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    main()
