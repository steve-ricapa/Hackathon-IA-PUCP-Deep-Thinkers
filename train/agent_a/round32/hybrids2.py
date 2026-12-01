"""Learned parameters, graph spectra and reduced tensor operators."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA
import torch
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .geometry2 import graph, triangles
from .continuation8 import fit
from .seasonal import sun
from .terrain import laplacian
from .operators2 import mlp, train


class Operator(nn.Module):
    def __init__(self,kind,active,shape,pos,vec):
        super().__init__(); self.kind,self.active=kind,active; self.shape=shape
        self.register_buffer('pos',torch.as_tensor(pos,dtype=torch.float32)); self.register_buffer('vec',torch.as_tensor(vec,dtype=torch.float32))
        self.enc=mlp(10,16,24); self.head=mlp(32,2,24); self.gate=mlp(10,6,16); self.free=mlp(16,2,24)
        self.register_buffer('types',torch.eye(4)); self.key=mlp(8,16,24); self.query=mlp(3,16,24); self.latent=nn.Parameter(torch.randn(8,16)*.05)
        a,b=shape; self.fc=mlp(24,12); self.y=nn.Parameter(torch.randn(a,4)*.3); self.x=nn.Parameter(torch.randn(b,4)*.3)
        self.mix=nn.Parameter(torch.randn(4,4,4)*.3); self.cv=nn.Parameter(torch.randn(4,2)*.3)
        self.cy=nn.Parameter(torch.randn(a,8)*.3); self.cx=nn.Parameter(torch.randn(b,8)*.3); self.cc=nn.Parameter(torch.randn(8,2)*.3)

    def forward(self,z):
        if self.kind=='tensor':
            a=self.fc(z)
            if self.active: return torch.einsum('bi,yi,ikj,xk,jc->byxc',a[:,:4],self.y,self.mix,self.x,self.cv)
            return torch.einsum('bi,yi,xi,ic->byxc',a[:,:8],self.cy,self.cx,self.cc)
        p=self.pos[None].expand(len(z),-1,-1)
        if self.kind=='typed':
            tag=self.types if self.active else torch.zeros_like(self.types)
            x=torch.cat((z[...,None],p[:,:,None].expand(-1,-1,4,-1),tag[None,None].expand(len(z),z.shape[1],-1,-1)),-1)
            k=self.key(x).reshape(len(z),-1,16); pool=(self.latent@k.transpose(1,2)/4).softmax(-1)@k
            q=self.query(self.pos); h=(q@pool.transpose(1,2)/4).softmax(-1)@pool
            return self.head(torch.cat((h,q[None].expand(len(z),-1,-1)),-1)).reshape(len(z),*self.shape,2)
        if self.kind=='parameters':
            if self.active:
                w=self.gate(z[...,:10]).reshape(*z.shape[:2],3,2).softmax(-2)
                h=(w*z[...,10:].reshape(*z.shape[:2],3,2)).sum(-2)
            else: h=self.free(z)
            return h.reshape(len(z),*self.shape,2)
        a=self.enc(torch.cat((z,p,torch.zeros_like(z[...,:3])),-1)); v=self.vec
        m=v@(v.T@a)
        h=self.head(torch.cat((a,m),-1)); return h.reshape(len(z),*self.shape,2)


def wind_memory(x,h,wind,adaptive):
    result=x.copy()
    for i in range(1,len(x)):
        if h[i]==h[i-1]+1:
            a=.55+.3*np.tanh((wind[i]-3)/3) if adaptive else .55
            if adaptive: a=a[:,None]
            result[i]=(1-a)*x[i]+a*result[i-1]
    return result


def causal_wind(x,h):
    y=x.copy()
    for i in range(2,len(x)):
        if h[i]-h[i-1]==h[i-1]-h[i-2]==1: y[i]=(x[i]+x[i-1]+x[i-2])/3
    return y


def smoke():
    a=np.arange(12.).reshape(6,1,2); h=np.array([0,1,2,5,6,7]); w=np.ones((6,1))
    np.testing.assert_allclose(wind_memory(a,h,w,True)[3],a[3]); np.testing.assert_allclose(causal_wind(a,h)[3],a[3])
    for k in ('tensor','typed','parameters','spectral'):
        a=torch.ones((3,24) if k=='tensor' else (3,24,16 if k=='parameters' else 4))
        for active in (False,True):
            m=Operator(k,active,(6,4),np.ones((24,3)),np.eye(24)[:,:8]); p=m(a)
            assert p.shape==(3,6,4,2); torch.testing.assert_close(p[:1],m(a[:1]))


def main():
    torch.set_num_threads(2); smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); dem=d.static['dem']; cd=grid.down(dem[None,...,None])[0,...,0]; p=cd.size
    iy,ix=np.meshgrid(np.linspace(-1,1,cd.shape[0]),np.linspace(-1,1,cd.shape[1]),indexing='ij')
    pos=np.stack((ix,iy,(cd-cd.mean())/cd.std()),-1).reshape(p,3)
    modes=[eigh(laplacian(cd,k),subset_by_index=(0,11))[1] for k in (False,True)]
    e,v=eigh(laplacian(cd,True)); region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    dy,dx=np.gradient(modes[1][:,1:9].reshape(*cd.shape,8),axis=(0,1))
    vectors=np.concatenate((np.stack((dx,dy),axis=2),np.stack((-dy,dx),axis=2)),axis=-1).reshape(2*p,16)
    vectors=np.linalg.qr(vectors)[0]; rows,seconds={},{}
    ten=lambda x:torch.as_tensor(x,dtype=torch.float32)
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); n=len(tr); ids=np.r_[tr,va]
        x,_,q,off,_,_=design(d,grid,tr,ids,h); mu,sd=x.mean(0),x.std(0).clip(.03)
        pc=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd); z=pc.transform((q-mu)/sd)/pc.explained_variance_.clip(.01)**.5
        gr=grid.down(bilinear(d.x[:va[-1]+1],d.static).astype(float)).reshape(va[-1]+1,p,4)
        hour=h[:len(gr)]%24; cl=np.stack([gr[tr[hour[tr]==j]].mean(0) for j in range(24)])
        a=(gr-cl[hour])/S; w=gr[...,2:]; wind=np.linalg.norm(w,axis=-1)
        y=grid.down((d.y[tr,...,2:]-off[:n,...,2:])/S[2:]); y=y.reshape(n,p,2)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        poles=np.stack([v@((v.T@a[ids,...,2:])/(1+l*e[:,None])) for l in (0,.2,1.)],2).reshape(len(ids),p,6)
        inp=np.concatenate((a[ids],np.broadcast_to(pos,(len(ids),p,3)),np.broadcast_to(pos,(len(ids),p,3)),poles),-1)
        sol=sun(h[ids],d.static['wrf_lats'].mean(),d.static['wrf_lons'].mean())
        yn=ten(y.reshape(n,*cd.shape,2))
        for id_ in ('C12','C13','K09','K07','K05','K04','E11','E04'):
            for active in (False,True):
                tick=perf_counter(); name=id_+('-new' if active else '-base')
                if id_ in ('C12','K09'):
                    sm=wind_memory(a[...,-2:],h[:len(a)],wind,active)[ids] if id_=='C12' else graph(a[ids],(causal_wind(w,h[:len(w)]) if active else w)[ids],cd,True)[...,-2:]
                    f=np.concatenate((a[ids],sm),-1); pred=local(f[:n],y,f[n:])
                elif id_=='C13':
                    b=Grid.apply(grid.dy,grid.dx,triangles(np.ones_like(dem)).T.reshape(32,*dem.shape,1)).reshape(32,p).T
                    if active:
                        # Reduced generalized Galerkin diffusion versus low-frequency Euclidean stiffness.
                        lam=eigh(b.T@laplacian(cd,True)@b,b.T@b,subset_by_index=(0,15))[1]; u=b@lam
                    else:
                        lam=eigh(b.T@laplacian(cd,False)@b,b.T@b,subset_by_index=(0,15))[1]; u=b@lam
                    pred=(fit(z[:n],(u.T@y).reshape(n,-1),z[n:]).reshape(len(va),16,2)); pred=u@pred
                elif id_=='K05':
                    f=np.c_[z,sol,.3*z*sol[:,None]] if active else np.c_[z,sol]
                    pred=(fit(f[:n],y.reshape(n,-1)@vectors,f[n:])@vectors.T).reshape(len(va),p,2)
                else:
                    kind={'K07':'parameters','K04':'spectral','E11':'tensor','E04':'typed'}[id_]
                    f={'parameters':inp,'spectral':a[ids],'tensor':z,'typed':a[ids]}[kind]; f=ten(f)
                    torch.manual_seed(32); model=Operator(kind,active,cd.shape,pos,modes[int(active)])
                    pred=train(model,f[:n],yn,f[n:]).reshape(len(va),p,2)
                f=ref.astype(float); zf=off[n:,...,2:]+grid.up(pred.reshape(len(va),*cd.shape,2))*S[2:]
                f[...,2:]+=.25*grid.parts(zf-f[...,2:])[0]; ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
                rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                     regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                     episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
                seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'hybrids2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                     finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


def local(x,y,q):
    from .terrain import local_fit
    return local_fit(x,y,q,list(range(x.shape[-1])))


if __name__=='__main__':
    main()
