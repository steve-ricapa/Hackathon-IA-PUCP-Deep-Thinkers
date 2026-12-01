"""Paired Bayesian stumps and privileged-objective screens, offline on CPU."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import eigh, solve
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def stumps(x,y,q,soft):
    rng=np.random.default_rng(32); d=x.shape[1]; k=12
    j=np.repeat(np.arange(d),3); cuts=np.quantile(x,[.25,.5,.75],axis=0).T.ravel()
    gate=lambda z: expit((z[:,j]-cuts)/.35) if soft else (z[:,j]>cuts).astype(float)
    a,b=gate(x),gate(q); g=np.stack((1-a,a),-1).transpose(1,0,2)
    var=.5; prior=.6/k
    gram=g.transpose(0,2,1)@g/var+np.eye(2)/prior; inv=np.linalg.inv(gram)
    root=np.linalg.cholesky(inv); score0=-.5*y.shape[1]*np.linalg.slogdet(gram)[1]
    pieces=np.zeros((k,*y.shape)); res=y.copy(); pred=np.zeros_like(q[:,:y.shape[1]])
    cols=np.zeros(k,int); coeff=np.zeros((k,2,y.shape[1]))
    for it in range(30):
        for t in range(k):
            res+=pieces[t]; rhs=g.transpose(0,2,1)@res/var; mu=inv@rhs
            log=score0+.5*(rhs*mu).sum((1,2)); prob=np.exp(log-log.max()); j=rng.choice(len(prob),p=prob/prob.sum())
            coef=mu[j]+root[j]@rng.standard_normal(mu[j].shape)
            pieces[t]=g[j]@coef; res-=pieces[t]; cols[t]=j; coeff[t]=coef
        if it>=10:
            w=b[:,cols]
            pred+=np.einsum('nk,kv->nv',1-w,coeff[:,0])+np.einsum('nk,kv->nv',w,coeff[:,1])
    return pred/20


def latent(x,y,q,weighted):
    kernel=lambda z:np.exp(-.5*cdist(z,x,'sqeuclidean')/x.shape[1]); k=kernel(x); b=kernel(q)
    spec,v=eigh(k); t=y.var(0).clip(.03); t=t/t.mean() if weighted else np.ones_like(t)
    return b@v@((v.T@y)/(np.maximum(spec,0)[:,None]+1/t))


def train(x,y,q,kind,active):
    torch.manual_seed(32); gen=torch.Generator().manual_seed(32)
    labels=KMeans(3,n_init=5,random_state=32).fit_predict(y) if kind=='prior' else None
    ten=lambda z:torch.as_tensor(z,dtype=torch.float32)
    c=4 if kind=='contrast' else y.shape[1]
    trunk=nn.Sequential(nn.Linear(x.shape[1],48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
    head=nn.Linear(32,c*(3 if kind=='prior' else 1)); gate=nn.Linear(32,3)
    opt=torch.optim.AdamW([*trunk.parameters(),*head.parameters(),*gate.parameters()],lr=.003)
    x,y,q=map(ten,(x,y,q)); n=len(x)
    for _ in range(20):
        for j in torch.randperm(n,generator=gen).split(64):
            opt.zero_grad(); h=trunk(x[j]); p=head(h); loss=0
            if kind=='prior':
                z=gate(h); p=(p.reshape(len(j),3,c)*z.softmax(1)[...,None]).sum(1)
                if active: loss=.05*F.cross_entropy(z,torch.as_tensor(labels[j.numpy()],dtype=torch.int64))
            elif kind=='contrast' and active and len(j)>1:
                target=torch.cdist(y[j],y[j]); target.fill_diagonal_(torch.inf)
                z=F.normalize(h,dim=1); sim=z@z.T/.4; sim=sim.masked_fill(torch.eye(len(j),dtype=torch.bool),-torch.inf)
                loss=.04*F.cross_entropy(sim,target.argmin(1))
            elif kind=='speed' and active:
                # Two two-component vectors from a fixed EOF-to-region operator.
                loss=.10*(torch.linalg.vector_norm(p.reshape(-1,2,2),dim=2)-torch.linalg.vector_norm(y[j].reshape(-1,2,2),dim=2)).square().mean()
            ((p-y[j]).square().mean()+loss).backward(); opt.step()
    with torch.inference_mode():
        h=trunk(q); p=head(h)
        if kind=='prior': p=(p.reshape(len(q),3,c)*gate(h).softmax(1)[...,None]).sum(1)
    return p.numpy()


def smoke():
    r=np.random.default_rng(32); x=r.normal(size=(40,6)); y=r.normal(size=(40,4))
    for f in (lambda q:latent(x,y,q,True),lambda q:stumps(x,y,q,True)):
        a=f(x[:4]); assert np.isfinite(a).all(); np.testing.assert_allclose(a[:1],f(x[:1]),atol=1e-12)


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); p=PCA(16,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=[p.transform((a-mu)/sd)/p.explained_variance_.clip(.01)**.5 for a in (x,q)]
        p=PCA(4,random_state=32,svd_solver='randomized').fit(y); zp=p.transform(y); common=np.sqrt(zp.var(0).mean()); z=zp/common
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        # F09: two predefined regions and their spatially averaged anomalous U/V.
        yy=y.reshape(len(y),*grid.shape,2); halves=np.array_split(np.arange(grid.shape[0]),2)
        reg=np.stack([yy[:,s].mean((1,2)) for s in halves],1).reshape(-1,4); rs=max(reg.std(),.01)
        arms={'D01-trees':lambda:ExtraTreesRegressor(n_estimators=80,max_depth=1,min_samples_leaf=16,random_state=32,n_jobs=2).fit(x,z).predict(q),
              'D01-hard':lambda:stumps(x,z,q,False),'D02-soft':lambda:stumps(x,z,q,True),
              'J10-shared':lambda:latent(x,z,q,False),'J10-learned':lambda:latent(x,z,q,True)}
        for id_,kind in [('J06','prior'),('F03','contrast'),('F09','speed')]:
            for flag in (False,True): arms[id_+('-new' if flag else '-base')]=lambda k=kind,t=flag:train(x,reg/rs if k=='speed' else z,q,k,t)
        for name,fn in arms.items():
            tick=perf_counter(); a=fn()
            if name.startswith('F09'):
                b=np.zeros((len(va),*grid.shape,2))
                for i,s in enumerate(halves): b[:,s]=a[:,None,None,2*i:2*i+2]*rs
            else: b=p.inverse_transform(a*common).reshape(len(va),*grid.shape,2)
            field=off[...,2:]+Grid.apply(qy,qx,b)*S[2:]
            f=ref.astype(float); f[...,2:]+=.25*grid.parts(field-f[...,2:])[0]
            ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'bayes2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                  finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
