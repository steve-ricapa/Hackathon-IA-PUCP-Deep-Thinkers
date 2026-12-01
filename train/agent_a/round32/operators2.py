"""Paired conditional neural operators: filters, branches and causal state."""
from datetime import datetime
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .geometry2 import anomalies


def mlp(a,b,w=32):
    return nn.Sequential(nn.Linear(a,w),nn.SiLU(),nn.Linear(w,b))


class Patch(nn.Module):
    def __init__(self,kind,active):
        super().__init__(); self.kind,self.active=kind,active
        self.filter=mlp(7,10); self.inr=nn.ModuleList((nn.Linear(7,32),nn.Linear(32,32),nn.Linear(32,4)))
        self.trunk=mlp(7,24); self.out=nn.Linear(24,4)

    def forward(self,x):
        if self.kind=='inr':
            f=torch.sin if self.active else F.silu
            return self.inr[2](f(self.inr[1](f(self.inr[0](x)))))
        z=self.trunk(x)
        if self.kind=='filter':
            # Reflect missing edges into the nearest domain cell, no periodic wrap.
            p=F.pad(x[...,:2].permute(0,3,1,2),(1,1,1,1),mode='replicate').permute(0,2,3,1)
            taps=torch.stack((p[:,1:-1,1:-1],p[:,:-2,1:-1],p[:,2:,1:-1],p[:,1:-1,:-2],p[:,1:-1,2:]),-1)
            scale=self.filter(x if self.active else torch.zeros_like(x)).reshape(*x.shape[:-1],2,5).softmax(-1)
            filtered=(scale*taps).sum(-1)
            z=z+self.trunk(torch.cat((filtered,x[...,2:]),-1))
        return self.out(z)


class Modal(nn.Module):
    def __init__(self,kind,active):
        super().__init__(); self.kind,self.active=kind,active
        self.encoder=mlp(24,16); self.matrix=mlp(24,64); self.base=nn.Linear(16,16)
        self.head=nn.Linear(16,16); self.branch=nn.ModuleList(mlp(24,8) for _ in range(4)); self.decode=nn.ModuleList(mlp(16,4) for _ in range(4))

    def forward(self,x):
        if self.kind=='branches':
            a=torch.stack([m(x) for m in self.branch],1)
            b=(a.sum(1,keepdim=True)-a)/3 if self.active else a
            return torch.cat([m(torch.cat((a[:,i],b[:,i]),-1)) for i,m in enumerate(self.decode)],-1)
        z=self.encoder(x); a,b=self.matrix(x if self.active else torch.zeros_like(x)).reshape(-1,2,16,2).unbind(1)
        return self.head(self.base(z)+.15*torch.einsum('bir,bjr,bj->bi',a.tanh(),b.tanh(),z))


class State(nn.Module):
    def __init__(self,kind,active):
        super().__init__(); self.kind,self.active=kind,active
        self.lift=nn.Linear(8,8); self.a=nn.Parameter(.12*torch.eye(8)); self.rate=nn.Parameter(torch.linspace(-2,2,8) if active else torch.zeros(1))
        self.out=mlp(16,16)

    def forward(self,x,valid):
        v=self.lift(x); v=v.tanh() if self.kind=='koopman' and self.active else v
        a=self.a/(1+self.a.norm()); s=torch.zeros_like(v[:,0]); terms=[]
        for i in range(v.shape[1]):
            past=s*valid[:,i,None]
            if self.kind=='koopman':
                pred=past@a.T; s=pred+v[:,i]; terms.append(((v[:,i]-pred).square()*valid[:,i,None]).mean())
            else:
                r=self.rate.sigmoid(); s=r*past+(1-r)*v[:,i]
        return self.out(torch.cat((s,x[:,-1]),-1)),torch.stack(terms).mean() if terms else s.new_zeros(())


def histories(z,h,ids):
    k=np.maximum(np.asarray(ids)[:,None]+np.arange(-5,1),0)
    consecutive=np.diff(h[k],axis=1)==1
    # Rows after a gap do not retain state from older windows.
    valid=np.c_[np.zeros(len(k),dtype=bool),consecutive]
    use=np.cumprod(np.c_[consecutive,np.ones(len(k),bool)][:,::-1],axis=1)[:,::-1]
    return z[k]*use[...,None],valid


def train(model,x,y,q,train_valid=None,query_valid=None):
    opt=torch.optim.AdamW(model.parameters(),lr=.003); gen=torch.Generator().manual_seed(32)
    for _ in range(16):
        for j in torch.randperm(len(x),generator=gen).split(48):
            opt.zero_grad()
            if train_valid is None: p,aux=model(x[j]),0
            else: p,aux=model(x[j],train_valid[j]); aux=.02*aux
            ((p-y[j]).square().mean()+aux).backward(); opt.step()
    with torch.inference_mode():
        return (model(q) if query_valid is None else model(q,query_valid)[0]).numpy()


def smoke():
    x=np.arange(48.).reshape(6,8); h=np.array([0,1,2,4,5,6]); z,v=histories(x,h,[4])
    np.testing.assert_array_equal(z[0,:4],0); assert not v[0,4] and v[0,5]
    for kind in ('filter','inr','branches','matrix','ssm','koopman'):
        for active in (False,True):
            if kind in ('ssm','koopman'):
                a=torch.ones(2,6,8); b=torch.ones(2,6); m=State(kind,active); p=m(a,b)[0]; q=m(a[:1],b[:1])[0]
            else:
                a=torch.ones(2,5,7,7) if kind in ('filter','inr') else torch.ones(2,24)
                m=Patch(kind,active) if a.ndim==4 else Modal(kind,active); p=m(a); q=m(a[:1])
            assert torch.isfinite(p).all(); torch.testing.assert_close(p[:1],q)


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; cd=grid.down(dem[None,...,None])[0,...,0]; cd=(cd-cd.mean())/cd.std()
    yy,xx=np.meshgrid(np.linspace(-1,1,cd.shape[0]),np.linspace(-1,1,cd.shape[1]),indexing='ij')
    pos=np.stack((xx,yy,cd),-1); region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    ten=lambda a:torch.as_tensor(a,dtype=torch.float32)
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); ids=np.r_[tr,va]; n=len(tr)
        x,_,q,off,_,_=design(d,grid,tr,ids,h); mu,sd=x.mean(0),x.std(0).clip(.03)
        pc=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        z=ten(pc.transform((q-mu)/sd)/pc.explained_variance_.clip(.01)**.5)
        raw=grid.down(bilinear(d.x[ids],d.static).astype(float))/S
        a,_=anomalies(raw,h[ids],n); local=ten(np.concatenate((a/a[:n].std((0,1,2)).clip(.01),np.broadcast_to(pos,(len(ids),*pos.shape))),-1))
        field=grid.down((d.y[tr]-off[:n])/S); sd=field.std((0,1,2)).clip(.01); flat=field.reshape(n,-1,4)
        bases=[PCA(4,random_state=32,svd_solver='randomized').fit(y) for y in flat.transpose(2,0,1)]
        scale=[p.explained_variance_.clip(.0001)**.5 for p in bases]
        target=ten(np.concatenate([p.transform(flat[...,i])/s for i,(p,s) in enumerate(zip(bases,scale))],1))
        allx=d.x[:va[-1]+1].reshape(va[-1]+1,-1).astype(float)/np.tile(S,d.x.shape[1]*d.x.shape[2]); mu,sp=allx[tr].mean(0),allx[tr].std(0).clip(.02)
        pc=PCA(8,random_state=32,svd_solver='randomized').fit((allx[tr]-mu)/sp)
        states,valid=map(ten,histories(pc.transform((allx-mu)/sp)/pc.explained_variance_.clip(.01)**.5,h,ids))
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        for id_,kind in [('E09','filter'),('E10','matrix'),('K10','branches'),('E15','inr'),('E13','ssm'),('E12','koopman')]:
            for active in (False,True):
                tick=perf_counter(); torch.manual_seed(32); name=id_+('-new' if active else '-base')
                if kind in ('filter','inr'):
                    pred=train(Patch(kind,active),local[:n],ten(field/sd),local[n:])*sd
                else:
                    if kind in ('ssm','koopman'):
                        a=train(State(kind,active),states[:n],target,states[n:],valid[:n],valid[n:])
                    else: a=train(Modal(kind,active),z[:n],target,z[n:])
                    pred=np.stack([p.inverse_transform(a[:,i*4:i*4+4]*s) for i,(p,s) in enumerate(zip(bases,scale))],-1).reshape(len(va),*grid.shape,4)
                f=ref.astype(float); f+=.25*grid.parts(off[n:]+grid.up(pred)*S-f)[0]; f[...,0]=f[...,0].clip(0,100)
                ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
                rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                     regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                     episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
                seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'operators2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                     finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
