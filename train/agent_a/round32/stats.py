"""One-step recursive feature metric, sensitivity ridge and weak inverse cycle."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def rbf(x,q):
    return np.exp(-cdist(x,q,'sqeuclidean')/(2*x.shape[1]))


def rfm(x,y,q,adaptive):
    c=y.mean(0); k=rbf(x,x); reg=np.eye(len(x))
    a=cho_solve(cho_factor(k+reg),y-c)
    if not adaptive:
        return rbf(q,x)@a+c
    # The RBF derivative w.r.t. a query is (anchor-query)*kernel/d.
    g=(np.einsum('ij,jk,jl->ilk',k,a,x,optimize=True)-x[:,:,None]*(k@a)[:,None,:])/x.shape[1]
    cov=np.einsum('ijk,ilk->jl',g,g,optimize=True)
    m=.5*np.eye(x.shape[1])+.5*x.shape[1]*cov/max(np.trace(cov),1e-20)
    l=np.linalg.cholesky(m)
    return rfm(x@l,y,q@l,False)


def sensitivity(x,y,q,noise):
    xm,ym=x.mean(0),y.mean(0); x=x-xm; q=q-xm; y=y-ym
    cov=x.T@x+len(x)*.05*noise
    return q@cho_solve(cho_factor(cov),x.T@y)+ym


def cycle(x,y,q,weight):
    xm,ym=x.mean(0),y.mean(0); x=x-xm; q=q-xm; y=y-ym
    inv=cho_solve(cho_factor(y.T@y+.1*len(y)*np.eye(y.shape[1])),y.T@x)
    # (Y-XB) and (X-XB inv) residuals with Frobenius norms, same ridge on B.
    c=np.eye(y.shape[1])+weight*(inv@inv.T)
    rhs=x.T@y+weight*(x.T@x)@inv.T
    v,u=np.linalg.eigh(x.T@x)
    w,t=np.linalg.eigh(c)
    coef=u@((u.T@rhs@t)/(v[:,None]*w[None,:]+.05*len(x)))@t.T
    return q@coef+ym


def main():
    d,m=inputs(); grid=Grid(d.static,9); rows={}; time={}
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,svd_solver='randomized',random_state=32).fit((x-mu)/sd)
        yp=PCA(n_components=4,svd_solver='randomized',random_state=32).fit(y)
        x,q=xp.transform((x-mu)/sd),xp.transform((q-mu)/sd); xsd=x.std(0).clip(.1)
        x,q,y=x/xsd,q/xsd,yp.transform(y)
        diff=np.diff(x,axis=0)[np.diff(h[tr])==1]; empirical=diff.T@diff
        noise=.5*np.eye(x.shape[1])+.5*x.shape[1]*empirical/np.trace(empirical)
        arms={'krr4':lambda:rfm(x,y,q,False),'rfm4':lambda:rfm(x,y,q,True),
              'ridge4':lambda:sensitivity(x,y,q,np.eye(x.shape[1])),
              'sensitivity4':lambda:sensitivity(x,y,q,noise),'cycle4':lambda:cycle(x,y,q,.05)}
        ref=reference(d,k,m); truth=d.y[va]; ss=evaluate(ref,truth)
        rows[k]={'r28':dict(sse=ss.tolist())}; time[k]={}
        for n,fit in arms.items():
            tick=perf_counter(); target=fit(); time[k][n]=perf_counter()-tick
            field=off.copy(); field[...,2:]+=Grid.apply(qy,qx,yp.inverse_transform(target).reshape(len(va),*grid.shape,2))*S[2:]
            blend=ref.copy(); blend[...,2:]+=.25*grid.parts(field[...,2:]-ref[...,2:])[0]
            for label,p in [('direct',field),('blend',blend)]:
                c,f=grid.parts((p[...,2:]-truth[...,2:])/S[2:]); cmp=evaluate(p,truth)
                rows[k][f'{n}/{label}']=dict(sse=cmp.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                             episodes={w:episodes(cmp,ss,h[va],t0,w) for w in (24,72,168)})
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'stats.json',dict(rows=rows,panel=panel,seconds=time))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
