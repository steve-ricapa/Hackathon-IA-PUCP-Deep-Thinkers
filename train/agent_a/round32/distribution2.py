"""Conditional distribution pilots; compare only the predictive mean for RMSE."""
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeRegressor
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def mlp(a,b):
    return nn.Sequential(nn.Linear(a,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,b))


class Flow(nn.Module):
    def __init__(self):
        super().__init__(); self.layers=nn.ModuleList(mlp(26,4) for _ in range(2))

    def forward(self,x,y,inverse=False):
        a,b=y.chunk(2,-1); total=torch.zeros_like(a[...,0])
        for layer in self.layers[::-1] if inverse else self.layers:
            if inverse: a,b=b,a
            m,s=layer(torch.cat((x,a),-1)).chunk(2,-1); s=s.tanh()
            b=b*(-s).exp()-m*(-s).exp() if inverse else b*s.exp()+m
            total=total+(-s if inverse else s).sum(-1)
            if not inverse: a,b=b,a
        return torch.cat((a,b),-1),total


def gaussian_opt(x,y,q,shrink):
    mu,ym=x.mean(0),y.mean(0); x,q=x-mu,q-mu; n=len(x)
    f=cho_factor(x.T@x+.1*n*np.eye(x.shape[1])); coef=cho_solve(f,x.T@(y-ym))
    p=q@coef
    if shrink:
        lev=lambda a:np.einsum('np,pn->n',a,cho_solve(f,a.T)).clip(1e-8)
        limit=np.quantile(lev(x),.9)
        p*=np.sqrt(np.minimum(1,limit/lev(q)))[:,None]
    return p+ym


def boost(x,y,q,natural):
    a=np.concatenate((x,q)); mu=np.broadcast_to(y.mean(0),(len(a),y.shape[1])).copy()
    s=np.broadcast_to(np.log(y.std(0).clip(.1)),mu.shape).copy()
    for i in range(36):
        error=y-mu[:len(x)]
        if natural and i%2:
            target=.5*(np.square(error*np.exp(-s[:len(x)]))-1).clip(-4,4)
            s=(s+.08*DecisionTreeRegressor(max_depth=2,min_samples_leaf=24,random_state=32).fit(x,target).predict(a)).clip(-2,2)
        else:
            # The natural mean gradient is y-mu; with a distributional objective
            # the shared split is chosen by inverse predicted variance weighting.
            wt=np.exp(-2*s[:len(x)]).mean(1) if natural else None
            mu+=.08*DecisionTreeRegressor(max_depth=2,min_samples_leaf=24,random_state=32).fit(x,error,sample_weight=wt).predict(a)
    return mu[len(x):]


def learn(x,y,q,kind):
    torch.manual_seed(32); gen=torch.Generator().manual_seed(320)
    x,y,q=map(lambda z:torch.as_tensor(z,dtype=torch.float32),(x,y,q))
    net=Flow() if kind=='flow' else mlp(29 if kind in ('diffusion','matching') else 24,8 if kind in ('nll','mse') else 4)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    abar=torch.cumprod(1-torch.linspace(.05,.38,12),dim=0)
    for _ in range(28):
        for j in torch.randperm(len(x),generator=gen).split(64):
            a,b=x[j],y[j]; opt.zero_grad()
            if kind=='flow':
                z,logdet=net(a,b,True); loss=(.5*z.square().sum(-1)-logdet).mean()
            elif kind in ('diffusion','matching'):
                e=torch.randn(b.shape,generator=gen)
                if kind=='diffusion':
                    k=torch.randint(12,(len(j),),generator=gen); t=k[:,None]/11
                    r=abar[k,None]; z=r.sqrt()*b+(1-r).sqrt()*e; target=e
                else:
                    t=torch.rand((len(j),1),generator=gen); z=(1-t)*e+t*b; target=b-e
                loss=(net(torch.cat((a,z,t),-1))-target).square().mean()
            else:
                z,s=net(a).chunk(2,-1); s=s.clamp(-2,2)
                loss=(.5*((b-z)*(-s).exp()).square()+s).mean() if kind=='nll' else (b-z).square().mean()
            loss.backward(); opt.step()
    with torch.inference_mode():
        if kind in ('nll','mse'): return net(q)[...,:4].numpy()
        eps=torch.randn((16,4),generator=torch.Generator().manual_seed(32)); eps=torch.cat((eps,-eps))
        a=q[:,None].expand(-1,len(eps),-1); z=eps[None].expand(len(q),-1,-1)
        if kind=='flow':
            z,_=net(a,z)
        else:
            for j in (range(11,-1,-1) if kind=='diffusion' else range(12)):
                t=torch.full((*z.shape[:2],1),j/(11 if kind=='diffusion' else 12))
                pred=net(torch.cat((a,z,t),-1))
                if kind=='matching': z=z+pred/12
                else:
                    prev=abar[j-1] if j else torch.tensor(1.)
                    y0=(z-(1-abar[j]).sqrt()*pred)/abar[j].sqrt()
                    z=prev.sqrt()*y0+(1-prev).sqrt()*pred
        return z.mean(1).numpy()


def smoke():
    net=Flow(); x=torch.rand(5,24); y=torch.rand(5,4); z,a=net(x,y); yy,b=net(x,z,True)
    torch.testing.assert_close(yy,y); torch.testing.assert_close(a+b,torch.zeros_like(a))
    r=np.random.default_rng(32); x=r.normal(size=(32,24)); y=r.normal(size=(32,4))
    np.testing.assert_allclose(gaussian_opt(x,y,x[:2],True)[:1],gaussian_opt(x,y,x[:1],True),atol=1e-12)


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); pc=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=[pc.transform((v-mu)/sd)/pc.explained_variance_.clip(.01)**.5 for v in (x,q)]
        p=PCA(4,random_state=32,svd_solver='randomized').fit(y); norm=p.explained_variance_.clip(.0001)**.5
        yt=p.transform(y)/norm; ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth)
        rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        arms={a:(lambda a=a:learn(x,yt,q,a)) for a in ('flow','diffusion','matching','nll','mse')}
        arms.update({'J07-shrink':lambda:gaussian_opt(x,yt,q,True),'J07-mean':lambda:gaussian_opt(x,yt,q,False),
                     'D14-natural':lambda:boost(x,yt,q,True),'D14-mean':lambda:boost(x,yt,q,False)})
        for name,fn in arms.items():
            tick=perf_counter(); pred=p.inverse_transform(fn()*norm)
            z=off[...,2:]+Grid.apply(qy,qx,pred.reshape(len(va),*grid.shape,2))*S[2:]
            f=ref.astype(float); f[...,2:]+=.25*grid.parts(z-f[...,2:])[0]
            ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'distribution2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
