"""R32 block 2: shared operators, regional messages, and grouped field fits."""
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation import anomaly


class ChannelOperator(nn.Module):
    def __init__(self, pos, shared, dynamic=False):
        super().__init__()
        self.register_buffer('pos', pos)
        self.shared, self.dynamic = shared, dynamic
        def mlp(i, h, o): return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))
        self.branch = mlp(32,40,24) if shared else nn.ModuleList(mlp(32,14,6) for _ in range(4))
        self.trunks = nn.ModuleList(mlp(5,24,6) for _ in range(4))
        self.gate = nn.Linear(32,4)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,x):
        a = self.branch(x).reshape(-1,4,6) if self.shared else torch.stack([f(x) for f in self.branch],1)
        g = .5*self.gate(x if self.dynamic else torch.zeros_like(x)).tanh()
        a = torch.cat((a[...,:3]*(1+g[...,None]),a[...,3:]*(1-g[...,None])), dim=-1)
        v = torch.stack([f(self.pos) for f in self.trunks])
        return torch.einsum('bcr,cpr->bpc', a, v)


def regional(z):
    z = z.permute(0,3,1,2)
    p = F.avg_pool2d(z,2,2,ceil_mode=True,count_include_pad=False)
    return F.interpolate(p, size=z.shape[-2:], mode='bilinear', align_corners=False).permute(0,2,3,1)


class RegionalMessage(nn.Module):
    def __init__(self, use_region):
        super().__init__()
        self.use_region = use_region
        self.local = nn.Sequential(nn.Linear(7,16), nn.SiLU(), nn.Linear(16,16))
        self.head = nn.Sequential(nn.Linear(32,16), nn.SiLU(), nn.Linear(16,4))

    def forward(self,x):
        z = self.local(x)
        return self.head(torch.cat((z, regional(z) if self.use_region else z),dim=-1))


def neural(model,x,y,q):
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    rng = torch.Generator().manual_seed(32)
    for _ in range(18):
        for i in torch.randperm(len(x),generator=rng).split(48):
            opt.zero_grad(); (model(x[i])-y[i]).square().mean().backward(); opt.step()
    with torch.inference_mode():
        return model(q).numpy()


def grouped_prox(a, l1, group):
    z = np.sign(a)*np.maximum(np.abs(a)-l1,0)
    norm = np.linalg.norm(z,axis=(1,2),keepdims=True)
    return z*np.maximum(0,1-group/np.maximum(norm,1e-20))


def groupfit(x,y,q,groups):
    mu,ym = x.mean(0), y.mean(0)
    x,y = x-mu,y-ym
    cov,rhs = x.T@x/len(x), x.T@y/len(x)
    step = 1/max(np.linalg.eigvalsh(cov)[-1],1e-8)
    l1 = .08*np.max(np.abs(rhs))
    group = .20*np.linalg.norm(rhs.reshape(4,-1,y.shape[1]),axis=(1,2)).max() if groups else 0
    b = np.zeros_like(rhs)
    for _ in range(140):
        v = (b-step*(cov@b-rhs)).reshape(4,-1,y.shape[1])
        b = grouped_prox(v,step*l1,step*group).reshape(b.shape)
    return (q-mu)@b+ym


def field_kernel(x,y,q, additive):
    dim = x.shape[1]//4
    def kernel(p):
        ds = np.stack([cdist(p[:,j:j+dim],x[:,j:j+dim],'sqeuclidean')/dim
                       for j in range(0,x.shape[1],dim)])
        return np.exp(-.5*ds).mean(0) if additive else np.exp(-.5*ds.mean(0))
    g = kernel(x) + np.eye(len(x))
    return kernel(q)@cho_solve(cho_factor(g),y-y.mean(0))+y.mean(0)


def smoke():
    x = torch.ones(2,5,7,7)
    torch.testing.assert_close(regional(x),x)
    for model, data, shape in [(RegionalMessage(True),x,(2,5,7,4)),
                               (ChannelOperator(torch.zeros(11,5),True,True),torch.rand(2,32),(2,11,4)),
                               (ChannelOperator(torch.zeros(11,5),False),torch.rand(2,32),(2,11,4))]:
        a = model(data)
        assert tuple(a.shape) == shape and torch.isfinite(a).all()
        torch.testing.assert_close(a[:1], model(data[:1]))
    z = np.array([[[2.,0.]],[[.25,-.1]]])
    np.testing.assert_allclose(grouped_prox(z,.5,.5), [[[1.,0.]],[[0.,0.]]])
    print('smoke: PASS',flush=True)


def main():
    torch.set_num_threads(2)
    smoke()
    started = datetime.now().astimezone().isoformat(timespec='seconds')
    d,m = inputs(); grid = Grid(d.static,9); rows,seconds = {},{}
    dem = d.static['dem']; coarse_dem = grid.down(dem[None,...,None])[0,...,0]
    elev = (coarse_dem-coarse_dem.mean())/coarse_dem.std()
    iy,ix = np.meshgrid(np.linspace(-1,1,grid.shape[0]),np.linspace(-1,1,grid.shape[1]),indexing='ij')
    ten = lambda a: torch.as_tensor(a,dtype=torch.float32)
    pos = ten(np.stack((ix,iy,elev,np.sin(np.pi*ix),np.sin(np.pi*iy)),axis=-1).reshape(-1,5))
    region = np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0 = setup(d,cut); ids = np.r_[tr,va]; n = len(tr)
        _,y,_,off,qy,qx = design(d,grid,tr,ids,h)
        gf,_ = anomaly(d.x[ids].astype(float)/S,h[ids],n)
        feats = []
        for channel in range(4):
            raw = gf[...,channel].reshape(len(ids),-1)
            x = (raw-raw[:n].mean(0))/raw[:n].std(0).clip(.02)
            pc = PCA(n_components=8,random_state=32,svd_solver='randomized').fit(x[:n])
            feats.append(pc.transform(x)/pc.explained_variance_.clip(.01)**.5)
        z = np.column_stack(feats)
        tr_y, _ = anomaly(d.y[tr].astype(float)/S,h[tr],n)
        local,_ = anomaly(bilinear(d.x[ids],d.static).astype(float)/S,h[ids],n)
        local = grid.down(local)
        local /= local[:n].std((0,1,2)).clip(.01)
        coords = np.broadcast_to(np.stack((ix,iy,elev),axis=-1),(len(ids),*grid.shape,3))
        local = ten(np.concatenate((local,coords),axis=-1))
        target = grid.down((d.y[tr]-off[:n])/S)
        target_sd = target.std((0,1,2)).clip(.01)
        label = ten(target/target_sd)
        ref,truth = reference(d,cut,m),d.y[va]
        base = evaluate(ref,truth)
        rows[cut] = {'r28':dict(sse=base.tolist())}; seconds[cut] = {}

        def record(name, candidate, channels, tick):
            p = ref.astype(float)
            p[...,channels] += .25*grid.parts(candidate-p[...,channels])[0]
            p[...,0] = p[...,0].clip(0,100)
            ss = evaluate(p,truth); error = (p-truth)/S
            c,f = grid.parts(error)
            rows[cut][name] = dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                   regional=[np.square(error[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                   episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name] = perf_counter()-tick

        allc,uv = slice(0,4),slice(2,4)
        for name,shared,dynamic in [('E02-separate',False,False),('E02-shared',True,False),('E03-dynamic',True,True)]:
            tick = perf_counter(); torch.manual_seed(32)
            coef = neural(ChannelOperator(pos,shared,dynamic),ten(z[:n]),label.reshape(n,-1,4),ten(z[n:]))
            field = off[n:]+grid.up(coef.reshape(len(va),*grid.shape,4)*target_sd)*S
            record(name,field,allc,tick)

        # The graph predicts anomalies of WRF, using the same climatology in both arms.
        yt = grid.down(tr_y); sd = yt.std((0,1,2)).clip(.01)
        cy = np.stack([(d.y[tr[h[tr]%24==j]]/S).mean(0) for j in range(24)])
        for name,use_region in [('E06-local',False),('E06-regional',True)]:
            tick = perf_counter(); torch.manual_seed(32)
            pred = neural(RegionalMessage(use_region),local[:n],ten(yt/sd),local[n:])
            record(name,(cy[h[va]%24]+grid.up(pred*sd))*S,allc,tick)

        for name,fit in [('D08-ridge',lambda:ridge(z[:n],y,z[n:])),
                         ('D08-lasso',lambda:groupfit(z[:n],y,z[n:],False)),
                         ('D08-sparse',lambda:groupfit(z[:n],y,z[n:],True)),
                         ('D12-joint',lambda:field_kernel(z[:n],y,z[n:],False)),
                         ('D12-additive',lambda:field_kernel(z[:n],y,z[n:],True))]:
            tick = perf_counter()
            p = Grid.apply(qy,qx,fit().reshape(len(va),*grid.shape,2))*S[2:]
            record(name,off[n:,...,uv]+p,uv,tick)
        print(cut, 'complete',flush=True)
    panel = {n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in panel.items()},flush=True)


if __name__ == '__main__':
    main()
