"""Matched train-only robustness and multiobjective optimization contrasts."""
from datetime import datetime
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def unit(z):
    return z/z.norm(dim=-1,keepdim=True).clamp_min(1e-7)


def weights(g):
    k=len(g); m=g@g.T; w=torch.full((k,),1/k); eye=torch.eye(k)
    for i in range(12):
        j=(m@w).argmin(); w=w+2/(i+2)*(eye[j]-w)
    return .8*w+.2/k


def project(g):
    a,b=g; ip=torch.dot(a,b).clamp_max(0)
    return .5*(a+b-ip*(a/a.square().sum().clamp_min(1e-8)+b/b.square().sum().clamp_min(1e-8)))


def pack(loss,pars):
    return torch.cat([a.flatten() for a in torch.autograd.grad(loss,pars,retain_graph=True)])


def diff_vectors(x,h):
    ids=np.flatnonzero(np.diff(h)==1)
    a=x[ids+1]-x[ids]; return a


def fit(x,y,q,w,delta,kind,active):
    torch.manual_seed(32); g=torch.Generator().manual_seed(32)
    ten=lambda a:torch.as_tensor(a,dtype=torch.float32)
    x,y,q,delta=map(ten,(x,y,q,delta)); regime=ten(w)>0
    trunk=nn.Sequential(nn.Linear(24,40),nn.SiLU(),nn.Linear(40,32),nn.SiLU()); head=nn.Linear(32,y.shape[1]); pars=list(trunk.parameters())
    def model(z): return head(trunk(z))
    opt=torch.optim.AdamW([*pars,*head.parameters()],lr=.003)
    for _ in range(16):
        for ids in torch.randperm(len(x),generator=g).split(64):
            opt.zero_grad(); a,b=x[ids],y[ids]; p=model(a); e=p-b; loss=e.square().mean(); surgery=None
            if kind in ('transport','physical'):
                rnd=torch.randn(a.shape,generator=g)
                if kind=='transport' and active:
                    v=a.detach().requires_grad_(); z=(model(v)-b).square().mean(); rnd=torch.autograd.grad(z,v)[0].detach()
                if kind=='physical' and active: rnd=delta[torch.randint(len(delta),(len(a),),generator=g)]
                p2=model(a+.35*unit(rnd)); loss=.5*(loss+(p2-b).square().mean())
            elif kind=='jacobian':
                z=torch.randn(a.shape,generator=g)
                if active: z=z*torch.linspace(.45,1.55,a.shape[-1])
                zz=unit(z)*.1
                loss=loss+.03*((model(a+zz)-model(a-zz))/.2).square().mean()
            elif kind=='spectral':
                mats=[p for p in pars if p.ndim==2]
                size=[torch.linalg.matrix_norm(p,ord=2).square() if active else p.square().sum()/min(p.shape) for p in mats]
                loss=loss+.002*sum(size)
            elif kind=='covariance' and active:
                flag=regime[ids]; left,right=e[flag],e[~flag]
                if min(len(left),len(right))>2:
                    cov=lambda a:(a-a.mean(0)).T@(a-a.mean(0))/(len(a)-1)
                    loss=loss+.04*(cov(left)-cov(right)).square().mean()
            elif kind=='pareto':
                ls=e.reshape(len(e),4,4).square().mean((0,2)); vv=torch.stack([pack(l,pars) for l in ls]).detach()
                loss=(ls*weights(vv)).sum() if active else ls.mean()
            elif kind=='scales':
                ls=torch.stack((e[:,:8].square().mean(),e[:,8:].square().mean())); vv=torch.stack([pack(l,pars) for l in ls]).detach()
                if active: surgery=project(vv)
                loss=ls.mean()
            loss.backward()
            if surgery is not None:
                at=0
                for p in pars: p.grad=surgery[at:at+p.numel()].view_as(p); at+=p.numel()
            opt.step()
    with torch.inference_mode(): return model(q).numpy()


def smoke():
    g=torch.tensor([[1.,0.],[-1.,1.]])
    torch.testing.assert_close(weights(g).sum(),torch.tensor(1.)); assert torch.isfinite(project(g)).all()
    a=np.arange(20).reshape(5,4); np.testing.assert_array_equal(diff_vectors(a,[1,2,4,5,6]),np.full((3,4),4))


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); n=len(tr); ids=np.r_[tr,va]
        a,_,b,off,qy,qx=design(d,grid,tr,ids,h)
        mu,sd=a.mean(0),a.std(0).clip(.03); p=PCA(24,random_state=32,svd_solver='randomized').fit((a-mu)/sd)
        v=p.transform((b-mu)/sd)/p.explained_variance_.clip(.01)**.5; x,q=v[:n],v[n:]
        diff=diff_vectors(x,h[tr]); wind=np.hypot(d.x[tr,...,2],d.x[tr,...,3]).mean((1,2)); wind-=np.median(wind)
        f=(d.y[tr]-off[:n])/S; coarse,fine=grid.parts(f)
        def label(z,rank):
            z=z.reshape(n,-1,z.shape[-1]); p=[PCA(rank,random_state=32,svd_solver='randomized').fit(zi) for zi in z.transpose(2,0,1)]
            s=[v.explained_variance_.clip(.0001)**.5 for v in p]
            y=np.column_stack([v.transform(z[...,i])/a for i,(v,a) in enumerate(zip(p,s))])
            def restore(q):
                return np.stack([v.inverse_transform(q[:,i*rank:(i+1)*rank]*a) for i,(v,a) in enumerate(zip(p,s))],-1).reshape(len(q),*dem.shape,len(p))
            return y,restore
        y,restore=label(coarse,4)
        cy,cr=label(coarse[...,2:],4); fy,fr=label(fine[...,2:],4)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        for id_,kind in [('I01','transport'),('I11','physical'),('F13','jacobian'),('I07','spectral'),('F12','covariance'),('I05','pareto'),('I06','scales')]:
            for flag in (False,True):
                tick=perf_counter(); name=id_+('-new' if flag else '-base')
                xy=np.c_[cy,fy] if kind=='scales' else y
                pred=fit(x,xy,q,wind,diff,kind,flag); z=ref.astype(float)
                if kind=='scales':
                    p=off[n:,...,2:]+(cr(pred[:,:8])+fr(pred[:,8:]))*S[2:]; z[...,2:]+=.25*(p-z[...,2:])
                else:
                    p=off[n:]+restore(pred)*S; z+=.25*grid.parts(p-z)[0]
                z[...,0]=z[...,0].clip(0,100); ss=evaluate(z,truth); err=(z-truth)/S; c,v=grid.parts(err)
                rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(v).sum()),
                                     regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                     episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
                seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'robust2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                   finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
