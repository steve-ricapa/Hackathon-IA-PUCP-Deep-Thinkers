"""E14: discrete recurrence versus bounded continuous control on observed paths."""
from time import perf_counter

import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


class Dynamics(nn.Module):
    def __init__(self, continuous):
        super().__init__(); self.continuous=continuous
        self.initial=nn.Linear(16,20)
        self.drift=nn.Sequential(nn.Linear(37,32),nn.Tanh(),nn.Linear(32,20))
        self.out=nn.Linear(36,4)

    def forward(self,x,dt):
        s=self.initial(x[:,0]).tanh()
        for i in range(7):
            d=dt[:,i:i+1].clamp(0,12); change=x[:,i+1]-x[:,i]; dd=d/12
            if self.continuous:
                rate=change/d.clamp_min(1)
                for _ in range(2): s=s+.1*d*self.drift(torch.cat((s,rate,dd),1)).tanh()
            else:
                s=s+.2*(d>0)*self.drift(torch.cat((s,change,dd),1)).tanh()
        return self.out(torch.cat((s,x[:,-1]),1))


def windows(x,h,ids):
    ix=(np.asarray(ids)[:,None]+np.arange(-7,1)).clip(0,len(x)-1)
    return x[ix],np.diff(h[ix],axis=1)


def main():
    torch.set_num_threads(2); d,m=inputs(); grid=Grid(d.static,9); rows={}; timing={}
    tensor=lambda z:torch.as_tensor(z,dtype=torch.float32)
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); _,y,_,off,qy,qx=design(d,grid,tr,va,h)
        raw=d.x[:va[-1]+1].reshape(va[-1]+1,-1).astype(float); mu,sd=raw[tr].mean(0),raw[tr].std(0).clip(.03)
        x=(raw-mu)/sd; pca=PCA(n_components=16,random_state=32,svd_solver='randomized').fit(x[tr])
        x=pca.transform(x)/pca.explained_variance_**.5
        a,b=map(tensor,windows(x,h[:len(x)],tr)); q,dt=map(tensor,windows(x,h[:len(x)],va))
        yp=PCA(n_components=4,random_state=32,svd_solver='randomized').fit(y); ys=yp.explained_variance_**.5
        target=tensor(yp.transform(y)/ys); ref=reference(d,k,m); truth=d.y[va]; base=evaluate(ref,truth)
        rows[k]={'r28':dict(sse=base.tolist())}; timing[k]={}
        for name,c in [('discrete',False),('continuous',True)]:
            start=perf_counter(); torch.manual_seed(32); model=Dynamics(c)
            opt=torch.optim.AdamW(model.parameters(),lr=.002); gen=torch.Generator().manual_seed(32)
            for _ in range(15):
                for ids in torch.randperm(len(tr),generator=gen).split(64):
                    opt.zero_grad(); (model(a[ids],b[ids])-target[ids]).square().mean().backward(); opt.step()
            with torch.inference_mode(): result=yp.inverse_transform(model(q,dt).numpy()*ys)
            p=off.copy(); p[...,2:]+=Grid.apply(qy,qx,result.reshape(len(va),*grid.shape,2))*S[2:]
            blend=ref.copy(); blend[...,2:]+=.25*grid.parts(p[...,2:]-ref[...,2:])[0]
            timing[k][name]=perf_counter()-start
            for label,z in [('direct',p),('blend',blend)]:
                ss=evaluate(z,truth); cc,ff=grid.parts((z[...,2:]-truth[...,2:])/S[2:])
                rows[k][f'{name}/{label}']=dict(sse=ss.tolist(),coarse=float(np.square(cc).sum()),fine=float(np.square(ff).sum()),
                                                episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'controlled.json',dict(rows=rows,panel=p,seconds=timing)); print({n:round(v['score'],6) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
