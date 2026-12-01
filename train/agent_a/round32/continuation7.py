"""Block 7: spatial support and causal residual temperature structure."""
from datetime import datetime
from time import perf_counter

import numpy as np
import torch
from scipy.fft import dctn
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation import anomaly
from .graph import edges


class Attention(nn.Module):
    def __init__(self, pos, points, local, kind):
        super().__init__(); self.kind=kind
        a=torch.as_tensor(pos,dtype=torch.float32); b=torch.as_tensor(points,dtype=torch.float32)
        self.register_buffer('pos',a); self.register_buffer('points',b)
        bias=-2*torch.cdist(b[:,:2],a).square(); mask=torch.zeros_like(bias,dtype=torch.bool)
        mask.scatter_(1,torch.as_tensor(local,dtype=torch.int64),True)
        self.register_buffer('bias',bias.masked_fill(~mask,-torch.inf) if kind=='local' else bias)
        self.register_buffer('bands',torch.nn.functional.one_hot(torch.as_tensor(np.minimum(7,np.floor((pos[:,0]+1)*4)),dtype=torch.int64),8).T.float())
        self.latent=nn.Parameter(torch.randn(8,16)*.1)
        self.src=nn.Linear(6,16); self.query=nn.Linear(3,16); self.head=nn.Sequential(nn.Linear(19,24),nn.SiLU(),nn.Linear(24,4))

    def forward(self,x):
        key=self.src(torch.cat((x,self.pos[None].expand(len(x),-1,-1)),dim=-1)).tanh()
        query=self.query(self.points)
        if self.kind in ('pool','latent'):
            if self.kind=='latent':
                key=(self.latent@key.transpose(1,2)/4).softmax(-1)@key
            else:
                key=(self.bands/self.bands.sum(1,keepdim=True).clamp_min(1))@key
            bias=0
        else:
            bias=self.bias
        out=(query@key.transpose(1,2)/4+bias).softmax(-1)@key
        return self.head(torch.cat((out,self.points[None].expand(len(x),-1,-1)),dim=-1))


def train(model,x,y,q):
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(32)
    for _ in range(12):
        for j in torch.randperm(len(x),generator=gen).split(32):
            opt.zero_grad(); (model(x[j])-y[j]).square().mean().backward(); opt.step()
    with torch.inference_mode(): return model(q).numpy()


def projection(temp,z):
    g=temp-temp.mean(1,keepdims=True)
    b=z-g*((g@z)/np.square(g).sum(1).clip(1e-12))[:,None]
    return b/np.linalg.norm(b,axis=1,keepdims=True).clip(1e-12)


def spatial_fit(x,y,q,classes):
    pred=np.zeros((len(q),*y.shape[1:])); ranks=(3,3,2) if classes.max() else (8,)
    for label,r in enumerate(ranks):
        keep=classes==label
        for v in range(y.shape[-1]):
            p=PCA(n_components=r,random_state=32,svd_solver='randomized').fit(y[:,keep,v])
            pred[:,keep,v]=p.inverse_transform(ridge(x,p.transform(y[:,keep,v]),q))
    return pred


def functional(field,y,n,weighted):
    field=dctn(field,axes=(1,2),norm='ortho')
    dy,dx=field.shape[1:3]
    f=(np.arange(dy)[:,None]/(dy-1))**2+(np.arange(dx)[None,:]/(dx-1))**2
    reg=(1+4*f)[None,:,:,None] if weighted else np.full((1,1,1,1),(1+4*f).mean())
    z=(field-field[:n].mean(0))/field[:n].std((0,1,2)).clip(.02)/np.sqrt(reg)
    x=z[:n].reshape(n,-1); q=z[n:].reshape(len(z)-n,-1)
    gram=x@x.T; gram.flat[::n+1]+=.05*n
    return q@(x.T@cho_solve(cho_factor(gram),y-y.mean(0)))+y.mean(0)


def smoke():
    p=np.linspace(-1,1,8); pos=np.column_stack((p,p)); points=np.zeros((3,3)); local=np.tile(np.arange(4),(3,1))
    x=torch.ones(2,8,4)
    for kind in ('local','global','latent','pool'):
        m=Attention(pos,points,local,kind); y=m(x)
        assert y.shape==(2,3,4) and torch.isfinite(y).all()
        torch.testing.assert_close(y[:1],m(x[:1]))
    a=np.array([[1.,2.,3.],[2.,3.,4.]]); z=np.array([1.,-2.,1.]); b=projection(a,z)
    np.testing.assert_allclose(np.sum(b*a,axis=1),0,atol=1e-12)
    print('smoke: PASS',flush=True)


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; cd=grid.down(dem[None,...,None])[0,...,0]; gfs=np.asarray(d.static['gfs_lats']); lon=d.static['gfs_lons']
    coord=lambda x,a:2*(x-a.min())/np.ptp(a)-1
    lattice=lambda a,b:np.stack(np.meshgrid(a,b,indexing='ij'),axis=-1)
    pos=lattice(coord(gfs,gfs),coord(lon,lon)).reshape(-1,2)
    points=np.concatenate((lattice(coord(grid.dy@d.static['wrf_lats'],gfs),coord(grid.dx@d.static['wrf_lons'],lon)),
                           ((cd-cd.mean())/cd.std())[...,None]),axis=-1).reshape(-1,3)
    local,*_=edges(d.static,grid)
    label=lambda a:np.searchsorted(np.sort(a.ravel(),kind='stable')[np.array([a.size//3,2*a.size//3])],a.ravel())
    topo=label(cd); lat=np.repeat(np.arange(cd.shape[0]),cd.shape[1]); bands=np.empty(cd.size,dtype=int)
    for j,i in enumerate(np.array_split(np.argsort(lat,kind='stable'),3)): bands[i]=j
    elevation=label(dem).reshape(dem.shape); z=(dem-dem.mean()).ravel()
    ten=lambda x:torch.as_tensor(x,dtype=torch.float32)
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); ids=np.r_[tr,va]; n=len(tr)
        x,y,q,off,qy,qx=design(d,grid,tr,ids,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); pc=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        v=pc.transform((q-mu)/sd)/pc.explained_variance_.clip(.01)**.5
        r28,truth=reference(d,cut,m),d.y[va]; base=evaluate(r28,truth)
        rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}

        def record(name,p,ch,tick,coarse=True):
            f=r28.astype(float); delta=p-f[...,ch]; f[...,ch]+=.25*(grid.parts(delta)[0] if coarse else delta)
            f[...,0]=f[...,0].clip(0,100); sse=evaluate(f,truth); error=(f-truth)/S; c,b=grid.parts(error)
            rows[cut][name]=dict(sse=sse.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(b).sum()),
                                 regional=[np.square(error[:,elevation==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(sse,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick

        g=bilinear(d.x[ids],d.static)[...,1].reshape(len(ids),-1); proj=projection(g,z)
        residual=(d.y[tr,...,1]-off[:n,...,1]).reshape(n,-1)
        y_t=(residual*proj[:n]).sum(1)
        clock=h[ids]%24; hour=np.array([y_t[clock[:n]==j].mean() for j in range(24)])[clock]
        for name,mode in [('X02-offset',0),('X02-hour',1),('X02-predicted',2)]:
            tick=perf_counter(); amp=hour[n:] if mode else np.zeros(len(va))
            if mode==2: amp=amp+ridge(v[:n],y_t-hour[:n],v[n:])
            p=off[n:,...,1:2]+(amp[:,None]*proj[n:]).reshape(len(va),*dem.shape,1)
            record(name,p,slice(1,2),tick,False)

        raw,_=anomaly(d.x[ids].astype(float)/S,h[ids],n)
        x=ten((raw/raw[:n].std((0,1,2)).clip(.02)).reshape(len(ids),-1,4))
        target=grid.down((d.y[tr]-off[:n])/S); sd=target.std((0,1,2)).clip(.01)
        yt=ten((target/sd).reshape(n,-1,4))
        for name,kind in [('E07-local','local'),('E07-global','global'),('E08-pool','pool'),('E08-latent','latent')]:
            tick=perf_counter(); torch.manual_seed(32)
            coef=train(Attention(pos,points,local,kind),x[:n],yt,x[n:])
            record(name,off[n:]+grid.up(coef.reshape(len(va),*grid.shape,4)*sd)*S,slice(0,4),tick)

        y_geo=target[...,2:].reshape(n,-1,2)
        for name,c in [('H09-global',np.zeros(cd.size,dtype=int)),('H09-latitude',bands),('H09-terrain',topo)]:
            tick=perf_counter(); pred=spatial_fit(v[:n],y_geo,v[n:],c)
            p=off[n:,...,2:]+grid.up(pred.reshape(len(va),*grid.shape,2))*S[2:]
            record(name,p,slice(2,4),tick)
        for name,w in [('D11-flat',False),('D11-sobolev',True)]:
            tick=perf_counter(); pred=functional(raw,y,n,w)
            p=off[n:,...,2:]+Grid.apply(qy,qx,pred.reshape(len(va),*grid.shape,2))*S[2:]
            record(name,p,slice(2,4),tick)
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation7.json',dict(rows=rows,panel=p,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
