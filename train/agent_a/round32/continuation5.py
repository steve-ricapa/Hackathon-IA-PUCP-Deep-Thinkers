"""R32 block 5: auxiliary objectives, optimization and conditional latent mean."""
from datetime import datetime
from time import perf_counter
from copy import deepcopy

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def vicreg(a,b):
    def penalty(z):
        z = z-z.mean(0)
        c = z.T@z/max(len(z)-1,1)
        sd = (c.diag()+1e-4).sqrt()
        return .02*(.5-sd).clamp_min(0).mean()+.005*(c-torch.diag_embed(c.diag())).square().mean()
    return .05*(a-b).square().mean()+penalty(a)+penalty(b)


def masked_loss(p,y,hidden):
    err = (p-y).reshape(-1,4,4)
    use = torch.arange(4)[None,:] != hidden[:,None]
    means = (err*use[...,None]).sum(0) / use.sum(0).clamp_min(1)[:,None]
    return err[use].square().mean()+.02*means.square().mean()


class Models(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(28,32),nn.SiLU(),nn.Linear(32,16))
        self.prior = nn.Linear(24,8)
        self.post = nn.Sequential(nn.Linear(40,24),nn.SiLU(),nn.Linear(24,8))

    def plain(self,h):
        return self.head(torch.cat((h,torch.zeros_like(h[...,:4])),dim=-1))

    def distribution(self,z):
        m,s = z.chunk(2,dim=-1)
        return m,s.clamp(-3,2)

    def conditional(self,h,y,rng):
        p,v = self.distribution(self.prior(h))
        q,u = self.distribution(self.post(torch.cat((h,y),dim=-1)))
        z = q+u.exp()*torch.randn(q.shape,generator=rng)
        kl = (v-u+.5*((2*u).exp()+(q-p).square())*(-2*v).exp()-.5).mean()
        return (self.head(torch.cat((h,z),dim=-1))-y).square().mean()+.1*kl

    def mean(self,h,eps):
        p,s = self.distribution(self.prior(h))
        z = p[:,None]+s.exp()[:,None]*eps
        return self.head(torch.cat((h[:,None].expand(-1,len(eps),-1),z),dim=-1)).mean(1)


def fit(x,y,q,arm):
    torch.manual_seed(32); model=Models(); opt=torch.optim.AdamW(model.parameters(),lr=.003)
    shuffle=torch.Generator().manual_seed(32); noise=torch.Generator().manual_seed(320)
    snapshots=[]; pars=list(model.parameters())
    for epoch in range(24):
        for ids in torch.randperm(len(x),generator=shuffle).split(64):
            a,b=x[ids],y[ids]; opt.zero_grad()
            if arm in ('view','vicreg'):
                z=[model.encoder(a*(torch.rand(a.shape,generator=noise)>=.15)) for _ in range(2)]
                loss=sum((model.plain(h)-b).square().mean() for h in z)/2
                if arm=='vicreg': loss=loss+vicreg(*z)
            elif arm=='cvae':
                loss=model.conditional(model.encoder(a),b,noise)
            elif arm=='mask':
                loss=masked_loss(model.plain(model.encoder(a)),b,torch.randint(4,(len(a),),generator=noise))
            else:
                loss=(model.plain(model.encoder(a))-b).square().mean()
            loss.backward()
            if arm in ('sam','double'):
                active=[p for p in pars if p.grad is not None]
                with torch.no_grad():
                    norm=torch.stack([p.grad.norm() for p in active]).norm().clamp_min(1e-8)
                    steps=[(.03 if arm=='sam' else 0)*p.grad/norm for p in active]
                    saved=[p.clone() for p in active] if arm=='sam' else None
                    for p,u in zip(active,steps): p.add_(u)
                opt.zero_grad()
                (model.plain(model.encoder(a))-b).square().mean().backward()
                if saved is not None:
                    with torch.no_grad():
                        for p,w in zip(active,saved): p.copy_(w)
            opt.step()
        if epoch>=16 and arm=='double': snapshots.append(deepcopy(model.state_dict()))
    with torch.inference_mode():
        if arm=='cvae':
            eps=torch.randn((16,4),generator=torch.Generator().manual_seed(32))
            return {'cvae':model.mean(model.encoder(q),torch.cat((eps,-eps))).numpy()}
        out={arm:model.plain(model.encoder(q)).numpy()}
        if snapshots:
            ema=snapshots[0].copy()
            for state in snapshots[1:]: ema={k:.8*v+.2*state[k] for k,v in ema.items()}
            swa={k:torch.stack([s[k] for s in snapshots]).mean(0) for k in ema}
            for n,state in [('ema',ema),('swa',swa)]:
                model.load_state_dict(state); out[n]=model.plain(model.encoder(q)).numpy()
        return out


def smoke():
    m=Models(); gen=torch.Generator().manual_seed(32)
    a=torch.rand(7,32,generator=gen); b=torch.rand(7,16,generator=gen)
    h=m.encoder(a); eps=torch.rand(32,4,generator=gen)
    q=m.mean(h,eps)
    torch.testing.assert_close(q[:1],m.mean(h[:1],eps))
    assert q.shape==b.shape and torch.isfinite(m.conditional(h,b,gen)) and torch.isfinite(vicreg(h,h))
    hid=torch.zeros(7,dtype=torch.int64); b2=b.clone(); b2[:,:4]+=100
    torch.testing.assert_close(masked_loss(q,b,hid),masked_loss(q,b2,hid))
    print('smoke: PASS',flush=True)


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    ten=lambda x:torch.as_tensor(x,dtype=torch.float32)
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); n=len(tr)
        x,_,q,off,qy,qx=design(d,grid,tr,np.r_[tr,va],h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        p=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=[ten(p.transform((z-mu)/sd)/p.explained_variance_.clip(.01)**.5) for z in (x,q[n:])]
        z=Grid.apply(qy.T@grid.py,qx.T@grid.px,grid.down((d.y[tr]-off[:n])/S)).reshape(n,-1,4)
        pcs=[PCA(n_components=4,random_state=32,svd_solver='randomized').fit(z[...,i]) for i in range(4)]
        scale=[p.explained_variance_.clip(.0001)**.5 for p in pcs]
        y=ten(np.concatenate([p.transform(z[...,i])/s for i,(p,s) in enumerate(zip(pcs,scale))],axis=1))
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth)
        rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        for arm in ('double','view','vicreg','mask','sam','cvae'):
            tick=perf_counter(); fits=fit(x,y,q,arm); fit_time=perf_counter()-tick
            for name,pred in fits.items():
                st=perf_counter()
                b=np.stack([p.inverse_transform(pred[:,4*i:4*i+4]*s) for i,(p,s) in enumerate(zip(pcs,scale))],axis=-1)
                p=off[n:]+Grid.apply(qy,qx,b.reshape(len(va),*grid.shape,4))*S
                p=ref.astype(float)+.25*grid.parts(p-ref)[0]; p[...,0]=p[...,0].clip(0,100)
                ss=evaluate(p,truth); err=(p-truth)/S; c,f=grid.parts(err)
                rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                     regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                     episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
                seconds[cut][name]=perf_counter()-st+fit_time
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation5.json',dict(rows=rows,panel=p,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
