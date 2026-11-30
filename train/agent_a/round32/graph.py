"""Matched bipartite transport with fixed or state-dependent four-corner weights."""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def edges(s,g):
    dem=g.down(s['dem'][None,...,None])[0,...,0]
    lat=(g.dy@s['wrf_lats'])[:,None]+np.zeros_like(dem)
    lon=(g.dx@s['wrf_lons'])[None,:]+np.zeros_like(dem)
    gy=s['gfs_lats'][::-1]; gx=s['gfs_lons']
    def locate(q,a):
        j=(np.searchsorted(a,q)-1).clip(0,len(a)-2); f=((q-a[j])/(a[j+1]-a[j])).clip(0,1)
        return j,f
    i,y=locate(lat.ravel(),gy); j,x=locate(lon.ravel(),gx)
    idx=np.stack([(len(gy)-1-i-a)*len(gx)+j+b for a,b in [(0,0),(0,1),(1,0),(1,1)]],1)
    w=np.stack([(1-y)*(1-x),(1-y)*x,y*(1-x),y*x],1)
    delta=np.stack([np.stack((a-y,b-x),1) for a,b in [(0,0),(0,1),(1,0),(1,1)]],1)
    d=(dem-dem.mean())/dem.std(); dy,dx=np.gradient(d)
    loc=np.stack([d.ravel(),dy.ravel(),dx.ravel()],1)
    return idx,w,delta,loc


class Transport(nn.Module):
    def __init__(self, w, delta, loc, learned):
        super().__init__(); self.learned=learned
        for n,x in [('w',w),('delta',delta),('loc',loc)]: self.register_buffer(n,torch.as_tensor(x,dtype=torch.float32))
        self.msg=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,16))
        self.gate=nn.Linear(16,1)
        self.head=nn.Sequential(nn.Linear(22,16),nn.SiLU(),nn.Linear(16,4))

    def forward(self,x,clock):
        b,p=x.shape[:2]; loc=self.loc[None].expand(b,-1,-1)
        msg=self.msg(torch.cat((x,self.delta[None].expand(b,-1,-1,-1),loc[:,:,None,:1].expand(-1,-1,4,-1)),-1))
        logits=.5*self.gate(msg).squeeze(-1).tanh()
        w=self.w[None]*(logits.exp() if self.learned else logits.mean(-1,keepdim=True).exp())
        w=w/w.sum(-1,keepdim=True)
        a=(msg*w[...,None]).sum(-2)
        return self.head(torch.cat((a,loc,clock[:,None].expand(-1,p,-1)),-1))


def main():
    torch.set_num_threads(2); d,m=inputs(); grid=Grid(d.static,9); idx,w,de,loc=edges(d.static,grid)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
    rows={}; timing={}
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); ids=np.r_[tr,va]; clock=h[ids]%24; y=d.y[tr]/S
        raw=d.x[ids]/S; aligned=bilinear(d.x[ids],d.static)/S
        def anomalies(a):
            c=np.stack([a[:len(tr)][clock[:len(tr)]==j].mean(0) for j in range(24)])
            return a-c[clock]
        x=anomalies(raw); x=x/x[:len(tr)].std((0,1,2)).clip(.02)
        x=tensor(x.reshape(len(ids),-1,4)[:,idx]); aligned=anomalies(aligned)
        cy=np.stack([y[h[tr]%24==j].mean(0) for j in range(24)])
        off=aligned+cy[clock]; target=grid.down(y-off[:len(tr)]).reshape(len(tr),-1,4)
        ts=target.std((0,1)).clip(.01); target=tensor(target/ts)
        phase=clock*np.pi/12
        clock=tensor(np.column_stack((np.sin(phase),np.cos(phase),np.ones_like(phase))))
        truth=d.y[va]; ref=reference(d,k,m); ss=evaluate(ref,truth)
        rows[k]={'r28':dict(sse=ss.tolist())}; timing[k]={}
        for arm in ('fixed','learned'):
            tick=perf_counter(); torch.manual_seed(32); model=Transport(w,de,loc,arm=='learned')
            opt=torch.optim.AdamW(model.parameters(),lr=.003); gen=torch.Generator().manual_seed(32)
            for _ in range(20):
                for j in torch.randperm(len(tr),generator=gen).split(32):
                    opt.zero_grad(); pred=model(x[j],clock[j]); (pred-target[j]).square().mean().backward(); opt.step()
            with torch.inference_mode():
                p=model(x[len(tr):],clock[len(tr):]).numpy()*ts
            direct=(off[len(tr):]+grid.up(p.reshape(len(va),*grid.shape,4)))*S
            timing[k][arm]=perf_counter()-tick
            for label,p in [('direct',direct),('blend',ref+.25*(direct-ref))]:
                cmp=evaluate(p,truth); c,f=grid.parts((p-truth)/S)
                rows[k][f'{arm}/{label}']=dict(sse=cmp.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                              episodes={w:episodes(cmp,ss,h[va],t0,w) for w in (24,72,168)})
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'graph.json',dict(rows=rows,panel=panel,seconds=timing))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
