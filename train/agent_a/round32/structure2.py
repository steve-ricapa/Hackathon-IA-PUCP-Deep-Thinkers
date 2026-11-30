"""Final structural, posterior and inner-forward R32 contrasts."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA, MiniBatchDictionaryLearning
import torch
from torch import nn

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation8 import fit
from .bayes2 import stumps
from .distribution2 import gaussian_opt
from .operators2 import mlp, train
from .terrain import laplacian


def frame(shape,orient):
    d,i=np.stack(np.indices(shape),-1).reshape(-1,2).T
    out=[]
    for j,a in enumerate(np.linspace(0,np.pi,4,endpoint=False)):
        for s in (2,4):
            for y in np.linspace(1,shape[0]-2,4):
                for x in np.linspace(1,shape[1]-2,3):
                    u=(d-y)*np.cos(a)+(i-x)*np.sin(a); v=-(d-y)*np.sin(a)+(i-x)*np.cos(a)
                    if not orient: u,v=d-y,i-x
                    t=(u/s)**2+(v/(s*2 if orient else s))**2
                    k=np.exp(-.5*t)*np.cos((1+j*.25)*u/s); k-=k.mean()
                    out.append(k/max(np.linalg.norm(k),1e-9))
    return np.stack(out,1)


def frame_fit(x,y,q,shape,orient):
    a=frame(shape,orient); yc=y-y.mean(0)
    rank=np.square(np.einsum('pk,npv->nkv',a,yc)).sum((0,2)); b=np.linalg.qr(a[:,np.argsort(rank)[-16:]])[0]
    z=(b.T@yc).reshape(len(y),-1)
    return b@fit(x,z,q).reshape(len(q),16,2)+y.mean(0)


def complex_fit(x,y,q,vector):
    yc=y-y.mean(0); z=yc[...,0]+1j*yc[...,1]
    if vector:
        eig=np.linalg.svd(z,full_matrices=False)[2][:8].conj().T
        a=z@eig; v=fit(x,np.c_[a.real,a.imag],q)
        p=(v[:,:8]+1j*v[:,8:])@eig.conj().T
        return np.stack((p.real,p.imag),-1)+y.mean(0)
    yp=PCA(16,random_state=32,svd_solver='randomized').fit(y.reshape(len(y),-1))
    return yp.inverse_transform(fit(x,yp.transform(y.reshape(len(y),-1)),q)).reshape(len(q),*y.shape[1:])


def dictionary(x,y,q,use):
    ym=y.mean(0); yc=(y-ym).reshape(len(y),-1); sd=max(yc.std(),.01); yc/=sd
    def atoms(a,n):
        model=MiniBatchDictionaryLearning(n_components=n, alpha=.6,max_iter=4,batch_size=128,
                                          random_state=32,transform_algorithm='lasso_cd',transform_max_iter=150)
        z=model.fit_transform(a); return z,model.components_
    if not use:
        a,b=atoms(yc,16); p=fit(x,a,q)@b
    else:
        a,b=atoms(yc,8); p=fit(x,a,q)@b; residual=yc-a@b
        for j in np.array_split(np.arange(yc.shape[1]),2):
            u,v=atoms(residual[:,j],4); p[:,j]+=fit(x,u,q)@v
    return (p*sd).reshape(len(q),*y.shape[1:])+ym


class Trunk(nn.Module):
    def __init__(self,pos):
        super().__init__(); self.trunk=mlp(3,8); self.branch=mlp(24,16)
        self.register_buffer('pos',torch.as_tensor(pos,dtype=torch.float32))

    def forward(self,x):
        return torch.einsum('nkv,pk->npv',self.branch(x).reshape(len(x),8,2),self.trunk(self.pos))


def branch(x,y,q,pos):
    torch.manual_seed(32); ten=lambda v:torch.as_tensor(v,dtype=torch.float32)
    model=Trunk(pos); sd=max(y.std(),.01)
    base=train(model,ten(x),ten(y/sd),ten(q))*sd
    with torch.inference_mode(): v=model.trunk(model.pos).numpy()
    basis=np.linalg.qr(v)[0]; a=(basis.T@y).reshape(len(y),-1)
    return base,basis@gaussian_opt(x,a,q,True).reshape(len(q),8,2)


def posterior_ridge(x,y,q,w=None,lam=.1):
    if w is None: w=np.full(len(x),1/len(x))
    a=w@x; b=w@y; z=x-a
    matrix=z.T@(w[:,None]*z)+lam*np.eye(x.shape[1]); beta=solve(matrix,z.T@(w[:,None]*(y-b)),assume_a='pos')
    return (q-a)@beta+b, matrix,beta,a


def implicit(x,y,q,inner,yv):
    eta=np.log(.1)
    for _ in range(18):
        lam=np.exp(eta); p,m,b,a=posterior_ridge(x,y,inner,lam=lam)
        gradient=-2*np.mean((p-yv)*((inner-a)@solve(m,b,assume_a='pos')))*lam
        eta=np.clip(eta-.6*gradient,-5,1)
    return posterior_ridge(x,y,q,lam=np.exp(eta))[0]


def bayes_blend(x,y,q,inner,yv):
    members=lambda z:np.stack([posterior_ridge(x,y,z,lam=l)[0] for l in (.03,.1,.35)])
    kv=members(inner); scale=max(y.var(),.01)
    lik=-12*np.square(kv-yv).mean((1,2))/scale
    p=members(q); return p.mean(0),np.einsum('i,ijv->jv',softmax(lik),p)


def block_boot(x,y,q,h,conditional):
    groups=(h-h[0])//72; _,ix=np.unique(groups,return_inverse=True)
    r=np.random.default_rng(32); ps=[]; mass=[]
    z=x[:,:4]; a=q[:,:4]; d=cdist(a,z,'sqeuclidean')/4
    k=np.exp(-.5*d)
    for _ in range(20):
        w=r.gamma(1.,1.,ix.max()+1)[ix]; w/=w.sum()
        ps.append(posterior_ridge(x,y,q,w)[0]); mass.append(k@w if conditional else np.ones(len(q)))
    v=np.array(mass); v=v/v.sum(0); return np.einsum('ft,ftv->tv',v,np.array(ps))


def smoke():
    r=np.random.default_rng(32); x=r.normal(size=(42,24)); y=r.normal(size=(42,18,2)); a=x[:3]
    for f in (lambda q:complex_fit(x,y,q,True),lambda q:frame_fit(x,y,q,(6,3),True),
              lambda q:block_boot(x,y.reshape(42,-1),q,np.arange(42)*8,True)):
        p=f(a); assert np.isfinite(p).all(); np.testing.assert_allclose(p[:1],f(a[:1]),atol=1e-10)


def main():
    torch.set_num_threads(2); smoke(); start=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); dem=d.static['dem']; cd=grid.down(dem[None,...,None])[0,...,0]
    iy,ix=np.indices(cd.shape); pos=np.stack((iy/max(iy.max(),1),ix/max(ix.max(),1),(cd-cd.mean())/cd.std()),-1).reshape(-1,3)
    e,vec=np.linalg.eigh(laplacian(cd,True)); reg=np.digitize(dem,np.quantile(dem,[1/3,2/3])); rows,seconds={},{}
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); n=len(tr); ids=np.r_[tr,va]; x,_,q,off,_,_=design(d,grid,tr,ids,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); p=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        z=p.transform((q-mu)/sd)/p.explained_variance_.clip(.01)**.5; x,q=z[:n],z[n:]
        y=grid.down((d.y[tr,...,2:]-off[:n,...,2:])/S[2:]).reshape(n,-1,2)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        def record(name,p,tick,offset=off[n:]):
            f=ref.astype(float); uv=offset[...,2:]+grid.up(p.reshape(len(va),*cd.shape,2))*S[2:]
            f[...,2:]+=.25*grid.parts(uv-f[...,2:])[0]; ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,reg==j]).sum((0,1)).tolist() for j in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick
        for id_,fn in [('H05',lambda a:frame_fit(x,y,q,cd.shape,a)),('H07',lambda a:dictionary(x,y,q,a)),
                       ('H08',lambda a:complex_fit(x,y,q,a)),('J09',lambda a:block_boot(x,y.reshape(n,-1),q,h[tr],a))]:
            for a in (False,True):
                tick=perf_counter(); record(id_+('-new' if a else '-base'),fn(a),tick)
        tick=perf_counter(); ctrl,candidate=branch(x,y,q,pos)
        record('K01-base',ctrl,tick); record('K01-new',candidate,tick)
        w=grid.down(bilinear(d.x[ids],d.static).astype(float))[...,2:].reshape(len(ids),-1,2)/S[2:]
        poles=np.stack([vec@((vec.T@w)/(1+l*e[:,None]))-w for l in (.1,.3,.7,1.3)],2)
        # Learn per-time/channel resolvent index using WRF exclusively within training.
        err=np.square(poles[:n]-y[:,:,None]).mean(1); param=err.argmin(1).astype(float)
        c=(param-param.mean(0))/param.std(0).clip(.1); xp=x[:,:8]; qp=q[:,:8]
        for a in (False,True):
            tick=perf_counter(); co=(stumps(xp,c,qp,False) if a else fit(xp,c,qp))*param.std(0).clip(.1)+param.mean(0)
            weights=softmax(-np.square(co[:,None,:]-np.arange(4)[None,:,None]),axis=1)
            record('K03-new' if a else 'K03-base',(weights[:,None]*poles[n:]).sum(2),tick)
        # Strictly inner training PCA: the validation rows have no role in normalization or basis construction.
        v=tr[-96:]; a=tr[h[tr]<h[v[0]]-24]; n0=len(a); ids0=np.r_[a,v,va]
        xx,_,qq,oo,_,_=design(d,grid,a,ids0,h); mu,sd=xx.mean(0),xx.std(0).clip(.03)
        p=PCA(24,random_state=32,svd_solver='randomized').fit((xx-mu)/sd); zz=p.transform((qq-mu)/sd)/p.explained_variance_.clip(.01)**.5
        yy=grid.down((d.y[np.r_[a,v],...,2:]-oo[:n0+len(v),...,2:])/S[2:]).reshape(n0+len(v),-1)
        z0,zv,zq=np.split(zz,[n0,n0+len(v)]); y0,yv=yy[:n0],yy[n0:]; oo=oo[n0+len(v):]
        tick=perf_counter(); record('F14-base',posterior_ridge(z0,y0,zq)[0],tick,oo)
        tick=perf_counter(); record('F14-new',implicit(z0,y0,zq,zv,yv),tick,oo)
        tick=perf_counter(); ctrl,bma=bayes_blend(z0,y0,zq,zv,yv)
        record('J08-base',ctrl,tick,oo); record('J08-new',bma,tick,oo)
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'structure2.json',dict(rows=rows,panel=panel,seconds=seconds,started=start,
                                      finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
