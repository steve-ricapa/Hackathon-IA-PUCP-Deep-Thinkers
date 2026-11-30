"""Small branch/trunk, group worst-risk, and mixture-mean pilots on CPU."""
from time import perf_counter

import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


class Basis(nn.Module):
    def __init__(self, pos, coordinates):
        super().__init__()
        self.register_buffer('pos',pos)
        self.branch=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
        self.trunk=nn.Sequential(nn.Linear(5,120),nn.SiLU(),nn.Linear(120,8)) if coordinates else None
        if self.trunk is None:
            self.free=nn.Parameter(torch.randn(4,len(pos)*2)*.05)

    def forward(self,x):
        w=self.free if self.trunk is None else self.trunk(self.pos).reshape(len(self.pos)*2,4).T
        return self.branch(x)@w


class Mixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,18))

    def forward(self,x):
        z=self.net(x); mean=z[:,2:10].reshape(-1,2,4)
        logw=z[:,:2].log_softmax(1); logs=z[:,10:].reshape(-1,2,4).clamp(-2,2)
        return (logw.exp()[...,None]*mean).sum(1),(logw,mean,logs)

    @staticmethod
    def nll(y,params):
        w,m,s=params
        return -torch.logsumexp(w-(s+.5*((y[:,None]-m)*(-s).exp()).square()).sum(2),1).mean()


def fit(x,y,q,model,arm,groups):
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(32); mass=torch.zeros(4)
    for _ in range(24):
        for ids in torch.randperm(len(x),generator=gen).split(64):
            opt.zero_grad(); output=model(x[ids]); target=y[ids]
            pred,params=output if isinstance(output,tuple) else (output,None)
            losses=(pred-target).square().mean(1); loss=losses.mean()
            if arm=='dro':
                local=groups[ids]; seen=local.unique(); risk=torch.stack([losses[local==j].mean() for j in seen])
                mass[seen]+=.05*risk.detach(); loss=.5*loss+.5*(mass[seen].softmax(0)*risk).sum()
            if arm=='mdn': loss=Mixture.nll(target,params)
            loss.backward(); opt.step()
    with torch.inference_mode():
        output=model(q)
    return (output[0] if isinstance(output,tuple) else output).numpy()


def main():
    torch.set_num_threads(2); d,m=inputs(); grid=Grid(d.static,9); rows={}; seconds={}
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32)
    j,i=np.indices(grid.shape); dem=grid.down(d.static['dem'][None,...,None])[0,...,0]
    u,v=(i/(i.max()/2)-1),(j/(j.max()/2)-1)
    pos=tensor(np.column_stack([a.ravel() for a in (u,v,(dem-dem.mean())/dem.std(),np.sin(np.pi*u),np.sin(np.pi*v))]))
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=xp.transform((x-mu)/sd),xp.transform((q-mu)/sd); sd=x.std(0).clip(.1)
        x,q=tensor(x/sd),tensor(q/sd)
        yp=PCA(n_components=4,random_state=32,svd_solver='randomized').fit(y)
        ym=y.mean(0); ys=np.sqrt(np.mean(np.var(y,axis=0))); zs=yp.explained_variance_**.5
        wind=np.hypot(d.x[tr,...,2],d.x[tr,...,3]).mean((1,2))
        groups=torch.as_tensor(np.searchsorted(np.quantile(wind,[.25,.5,.75]),wind))
        truth=d.y[va]; ref=reference(d,k,m); base=evaluate(ref,truth)
        rows[k]={'r28':dict(sse=base.tolist())}; seconds[k]={}
        for arm in ('free','trunk','dro','mixture-mse','mdn'):
            tick=perf_counter(); torch.manual_seed(32)
            ismix=arm in ('mixture-mse','mdn')
            model=Mixture() if ismix else Basis(pos,arm=='trunk')
            labels=yp.transform(y)/zs if ismix else (y-ym)/ys
            target=fit(x,tensor(labels),q,model,arm,groups)
            target=yp.inverse_transform(target*zs) if ismix else target*ys+ym
            coarse=Grid.apply(qy,qx,target.reshape(len(q),*grid.shape,2))*S[2:]
            field=off.copy(); field[...,2:]+=coarse
            blend=ref.copy(); blend[...,2:]+=.25*grid.parts(field[...,2:]-ref[...,2:])[0]
            seconds[k][arm]=perf_counter()-tick
            for label,p in [('direct',field),('blend',blend)]:
                ss=evaluate(p,truth); c,f=grid.parts((p[...,2:]-truth[...,2:])/S[2:])
                rows[k][f'{arm}/{label}']=dict(sse=ss.tolist(),params=sum(p.numel() for p in model.parameters()),
                                               coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                               episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'neural.json',dict(rows=rows,panel=panel,seconds=seconds))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
