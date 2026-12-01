"""I04: matched four-channel shared-gradient projection versus ERM."""
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def combine(g, project, orders):
    products=g@g.T; norm=products.diag().clamp_min(1e-20)
    if not project: return g.mean(0), products
    out=[]
    for i in range(len(g)):
        p=g[i].clone()
        for j in orders[i]:
            if i!=j:
                other=g[j]; p=p+(torch.dot(p,other).clamp_max(0)/norm[j])*(-other)
        out.append(p)
    return torch.stack(out).mean(0),products


def fit(x,y,q,project):
    torch.manual_seed(32); rng=np.random.default_rng(32); gen=torch.Generator().manual_seed(32)
    trunk=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU()); head=nn.Linear(24,16)
    pars=list(trunk.parameters()); opt=torch.optim.AdamW([*pars,*head.parameters()],lr=.003)
    conflict=0; count=0
    for _ in range(16):
        for i in torch.randperm(len(x),generator=gen).split(64):
            opt.zero_grad(); p=head(trunk(x[i])).reshape(-1,4,4)
            ls=(p-y[i]).square().mean((0,2)); gathered=[]
            for j in range(4):
                g=torch.autograd.grad(ls[j],pars,retain_graph=True); gathered.append(nn.utils.parameters_to_vector(g))
            vec,prod=combine(torch.stack(gathered),project,[rng.permutation(4).tolist() for _ in range(4)])
            conflict+=int((prod<0).sum()); count+=12
            for w,gg in zip(head.parameters(),torch.autograd.grad(ls.mean(),list(head.parameters()))): w.grad=gg
            pos=0
            for w in pars: w.grad=vec[pos:pos+w.numel()].view_as(w); pos+=w.numel()
            opt.step()
    with torch.inference_mode(): pred=head(trunk(q)).reshape(-1,4,4).numpy()
    return pred,conflict/count


def main():
    torch.set_num_threads(2); d,m=inputs(); grid=Grid(d.static,9); rows={}; timing={}
    ten=lambda z:torch.as_tensor(z,dtype=torch.float32)
    for k in CUTS:
        tr,va,_,h,t0=setup(d,k); x,_,q,offset,qy,qx=design(d,grid,tr,np.r_[tr,va],h)
        mu,sd=x.mean(0),x.std(0).clip(.03); pc=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        a=ten(pc.transform((x-mu)/sd)/pc.explained_variance_**.5); b=ten(pc.transform((q[len(tr):]-mu)/sd)/pc.explained_variance_**.5)
        z=Grid.apply(qy.T@grid.py,qx.T@grid.px,grid.down((d.y[tr]-offset[:len(tr)])/S)).reshape(len(tr),-1,4)
        basis=[PCA(n_components=4,random_state=32,svd_solver='randomized').fit(f) for f in z.transpose(2,0,1)]
        scales=[p.explained_variance_**.5 for p in basis]
        y=ten(np.stack([p.transform(z[...,i])/s for i,(p,s) in enumerate(zip(basis,scales))],1))
        truth=d.y[va]; ref=reference(d,k,m); old=evaluate(ref,truth); rows[k]={'r28':dict(sse=old.tolist())}; timing[k]={}
        for name,proj in [('erm',False),('pcgrad',True)]:
            start=perf_counter(); target,rate=fit(a,y,b,proj)
            pred=np.stack([p.inverse_transform(target[:,i]*s) for i,(p,s) in enumerate(zip(basis,scales))],2)
            field=offset[len(tr):]+Grid.apply(qy,qx,pred.reshape(len(va),*grid.shape,4))*S
            timing[k][name]=perf_counter()-start
            for label,p in [('direct',field),('blend',ref+.25*(field-ref))]:
                ss=evaluate(p,truth); c,f=grid.parts((p-truth)/S)
                rows[k][f'{name}/{label}']=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),conflict=rate,
                                              episodes={w:episodes(ss,old,h[va],t0,w) for w in (24,72,168)})
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'gradient.json',dict(rows=rows,panel=p,seconds=timing))
    print({n:round(v['score'],6) for n,v in p.items()},[rows[k]['pcgrad/blend']['conflict'] for k in CUTS],flush=True)


if __name__=='__main__':
    main()
