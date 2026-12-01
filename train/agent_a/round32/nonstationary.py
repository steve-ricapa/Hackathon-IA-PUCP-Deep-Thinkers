"""Three cheap controls for input-dependent kernels, model trees and sparse atoms."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.decomposition import MiniBatchDictionaryLearning, PCA
from sklearn.tree import DecisionTreeRegressor

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def gibbs(x,q,s,t):
    a=s[None,:]**2+t[:,None]**2
    # Isotropic location-dependent Gaussian convolution, normalized to unit diagonal.
    return (2*s[None,:]*t[:,None]/a)**(x.shape[1]/2)*np.exp(-cdist(q,x,'sqeuclidean')/(x.shape[1]*a))


def gp(x,y,q,s,t):
    u=y.mean(0); gram=gibbs(x,x,s,s); gram.flat[::len(x)+1]+=1
    return gibbs(x,q,s,t)@cho_solve(cho_factor(gram),y-u)+u


def tree(x,y,q):
    t=DecisionTreeRegressor(max_depth=2,min_samples_leaf=64,random_state=32).fit(x,y)
    in_leaf=t.apply(x); out_leaf=t.apply(q)
    p=ridge(x,y,q); r=y-ridge(x,y,x)
    for i in np.unique(out_leaf):
        a,b=in_leaf==i,out_leaf==i
        p[b]+=.5*ridge(x[a],r[a],q[b])
    return t.predict(q),p


def main():
    d,m=inputs(); grid=Grid(d.static,9); rows={}; secs={}
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        z,v=xp.transform((x-mu)/sd),xp.transform((q-mu)/sd); sd=z.std(0).clip(.1); z,v=z/sd,v/sd
        yp=PCA(n_components=8,random_state=32,svd_solver='randomized').fit(y); a=yp.transform(y)
        wind=np.hypot(d.x[...,2],d.x[...,3]).mean((1,2)); lo,hi=np.quantile(wind[tr],[.25,.75]);
        ell=lambda i: .75+.5*np.clip((wind[i]-lo)/max(hi-lo,1e-9),0,1)
        start=perf_counter(); plain=gp(z,a,v,np.ones(len(z)),np.ones(len(v))); nonstat=gp(z,a,v,ell(tr),ell(va))
        leaf,local=tree(z,a,v); arms={'krr8':plain,'gibbs8':nonstat,'ridge8':ridge(z,a,v),'tree':leaf,'local':local}
        ymu=y.mean(0); yscale=np.sqrt(np.mean(np.var(y,axis=0)))
        dic=MiniBatchDictionaryLearning(n_components=8,alpha=.45,batch_size=64,max_iter=10,
                                         random_state=32,transform_algorithm='lasso_lars',transform_alpha=.45)
        dense=(y-ymu)/yscale; co=dic.fit_transform(dense)
        arms={k:yp.inverse_transform(p) for k,p in arms.items()}
        arms['sparse']=ridge(z,co,v)@dic.components_*yscale+ymu
        ref=reference(d,k,m); yy=d.y[va]; s=evaluate(ref,yy)
        rows[k]={'r28':dict(sse=s.tolist())}
        for n,p in arms.items():
            field=off.copy(); field[...,2:]+=Grid.apply(qy,qx,p.reshape(len(va),*grid.shape,2))*S[2:]
            mix=ref.copy(); mix[...,2:]+=.25*grid.parts(field[...,2:]-ref[...,2:])[0]
            for label,b in [('direct',field),('blend',mix)]:
                ss=evaluate(b,yy); c,f=grid.parts((b[...,2:]-yy[...,2:])/S[2:]);
                rows[k][f'{n}/{label}']=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                             episodes={w:episodes(ss,s,h[va],t0,w) for w in (24,72,168)})
        secs[k]=perf_counter()-start
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'nonstationary.json',dict(rows=rows,panel=p,seconds=secs))
    print({n:round(v['score'],6) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
