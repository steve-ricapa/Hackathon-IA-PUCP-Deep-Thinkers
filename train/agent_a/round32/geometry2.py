"""Paired early screens of graph, spatial responses and multiscale bases."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.fft import dctn, idctn
from scipy.linalg import eigh, cholesky, solve_triangular
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation3 import hats
from .continuation8 import fit
from .terrain import laplacian, local_fit


def anomalies(z,h,n):
    clim=np.stack([z[:n][h[:n]%24==j].mean(0) for j in range(24)])
    return z-clim[h%24],clim[h%24]


def graph(x,wind,dem,directed):
    nx=dem.shape[1]; p=np.arange(dem.size).reshape(dem.shape)
    j=np.stack([p,np.roll(p,1,0),np.roll(p,-1,0),np.roll(p,1,1),np.roll(p,-1,1)],-1).reshape(-1,5)
    offset=np.stack((j%nx-p.ravel()[:,None]%nx,j//nx-p.ravel()[:,None]//nx),-1)
    weight=np.exp(-np.abs(dem.ravel()[j]-dem.ravel()[:,None])/600)*(np.abs(offset).sum(-1)<=1)
    z=wind/(np.linalg.norm(wind,axis=-1,keepdims=True)+1)
    w=weight[None]*np.exp(-np.einsum('tpv,pkv->tpk',z,offset) if directed else np.zeros((1,*weight.shape)))
    w=(w/w.sum(-1,keepdims=True)).astype(x.dtype)
    out=x
    for _ in range(3): out=np.einsum('tpk,tpkv->tpv',w,out[:,j])
    return out


def green(x,wind,shape,directed):
    pos=np.stack(np.indices(shape)[::-1],-1).reshape(-1,2)
    diff=pos[None]-pos[:,None]; distance=np.square(diff).sum(-1)
    out=np.empty_like(x)
    for i in range(0,len(x),32):
        v=wind[i:i+32].mean(1); v=v/(np.linalg.norm(v,axis=1,keepdims=True)+1)
        shift=np.einsum('tv,pqv->tpq',v,diff) if directed else 0
        k=np.exp(-distance/8-.35*shift)
        if not directed: k=k[None]
        out[i:i+32]=(k/k.sum(-1,keepdims=True))@x[i:i+32]
    return out


def triangles(w):
    hy=hats(w.mean(1),8); hx=hats(w.mean(0),4)
    y=(hy.T@np.arange(len(hy)))/hy.sum(0); x=(hx.T@np.arange(len(hx)))/hx.sum(0)
    y[0],y[-1]=0,len(hy)-1; x[0],x[-1]=0,len(hx)-1
    nodes=np.stack(np.meshgrid(y,x,indexing='ij'),-1).reshape(-1,2)
    t=Delaunay(nodes); pts=np.stack(np.indices(w.shape),-1).reshape(-1,2)
    i=t.find_simplex(pts); assert np.min(i)>=0
    a=np.einsum('ijk,ik->ij',t.transform[i,:2],pts-t.transform[i,2]); a=np.c_[a,1-a.sum(1)]
    b=np.zeros((len(pts),len(nodes))); b[np.arange(len(pts))[:,None],t.simplices[i]]=a
    return b


def lifting(field,dem,terrain):
    p,q=field[:,::2],field[:,1::2]; z=(q-p)
    w=np.clip(.5+(dem[1::2]-dem[::2])/(2*1200),.15,.85) if terrain else np.full(len(z[0]),.5)
    base=p+w[:,None]*z
    return base,z,w


def undo(base,detail,w):
    p=base-w[:,None]*detail
    return np.stack((p,p+detail),axis=2).reshape(len(p),-1,p.shape[-1])


def kernel(x,q):
    return np.exp(-.5*cdist(q,x,'sqeuclidean')/x.shape[1])


def convolved(x,y,q,ell):
    # Covariance of two independent latent processes, one smoothed before observation.
    k=x@x.T/x.shape[1]+np.eye(len(x)); a=kernel(x,x); mix=kernel(x,q)
    l=cholesky(k,lower=True); ai=solve_triangular(l,a,lower=True)
    ew,ev=eigh(solve_triangular(l,ai.T,lower=True).T)
    w,v=eigh((np.eye(len(ell))+.4*ell)); s=1/w**2
    mean=y.mean(0); u=solve_triangular(l,(y-mean).reshape(len(x),-1),lower=True)
    u=(ev.T@u).reshape(len(x),len(s),2); u=np.einsum('npj,pk->nkj',u,v)
    u/=1+np.maximum(ew,0)[:,None,None]*s[None,:,None]
    p=solve_triangular(l,ev,lower=True,trans='T')
    out=(q@x.T/x.shape[1]@p@u.reshape(len(x),-1)).reshape(len(q),len(s),2)
    out+=(mix@p@(u*s[None,:,None]).reshape(len(x),-1)).reshape(out.shape)
    return np.einsum('nkj,pk->npj',out,v)+mean


def smoke():
    d=np.arange(30.).reshape(6,5); x=np.ones((2,d.size,4)); w=np.ones((2,d.size,2))
    for f in (lambda z,u:graph(z,u,d,True),lambda z,u:green(z,u,d.shape,True)):
        np.testing.assert_allclose(f(x,w),x,atol=1e-12)
        np.testing.assert_allclose(f(x,w)[:1],f(x[:1],w[:1]),atol=1e-12)
    b=triangles(np.ones((23,12))); np.testing.assert_allclose(b.sum(-1),1); assert np.linalg.matrix_rank(b)==32
    y=np.random.default_rng(32).normal(size=x.shape)
    np.testing.assert_allclose(undo(*lifting(y,d.ravel(),True)),y,atol=1e-12)
    r=np.random.default_rng(32); a=r.normal(size=(20,5)); b=r.normal(size=(20,6,2)); k=laplacian(np.zeros((3,2)))
    assert np.linalg.eigvalsh(k)[0]>=-1e-12
    np.testing.assert_allclose(convolved(a,b,a[:2],k)[:1],convolved(a,b,a[:1],k),atol=1e-12)


def main():
    smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); dem=d.static['dem']; cd=grid.down(dem[None,...,None])[0,...,0]
    rough=np.abs(dem-grid.up(cd[None,...,None])[0,...,0]); rough=1+3*rough/max(rough.mean(),1)
    region=np.digitize(dem,np.quantile(dem,[1/3,2/3])); rows,seconds={},{}
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); n=len(tr); ids=np.r_[tr,va]
        x,_,q,off,_,_=design(d,grid,tr,ids,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); p=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        v=p.transform((q-mu)/sd)/p.explained_variance_.clip(.01)**.5
        raw=grid.down(bilinear(d.x[ids],d.static).astype(float)); wind=raw[...,2:].reshape(len(ids),-1,2)
        a,_=anomalies(raw.reshape(len(ids),-1,4)/S,h[ids],n)
        y=grid.down((d.y[tr]-off[:n])/S).reshape(n,-1,4)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth)
        rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}

        def emit(name,p,sl,tick):
            f=ref.astype(float); pred=off[n:,...,sl]+grid.up(p.reshape(len(va),*grid.shape,-1))*S[sl]
            f[...,sl]+=.25*grid.parts(pred-f[...,sl])[0]; f[...,0]=f[...,0].clip(0,100)
            ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick

        for name,fn in [('C05-symmetric',lambda:graph(a,wind,cd,False)),('C05-directed',lambda:graph(a,wind,cd,True)),
                        ('C14-anchor',lambda:a),('C14-radial',lambda:green(a,wind,cd.shape,False)),
                        ('C14-directed',lambda:green(a,wind,cd.shape,True))]:
            tick=perf_counter(); z=np.concatenate((a,fn()),-1)
            emit(name,local_fit(z[:n],y[...,:2],z[n:],list(range(8))),slice(0,2),tick)

        uv=slice(2,4); y=y[...,uv]; mat=y.reshape(n,-1)
        for name,prior in [('H02-uniform',np.ones_like(rough)),('H02-adaptive',rough)]:
            tick=perf_counter(); b=Grid.apply(grid.dy,grid.dx,triangles(prior).T.reshape(32,*dem.shape,1)).reshape(32,-1).T
            b=np.linalg.qr(b)[0]; z=np.einsum('pk,npv->nkv',b,y).reshape(n,-1)
            emit(name,np.einsum('pk,nkv->npv',b,fit(v[:n],z,v[n:]).reshape(len(va),32,2)),uv,tick)

        count=cd.size//2*2
        for name,t in [('H04-haar',False),('H04-lift',True)]:
            tick=perf_counter(); p,q,w=lifting(y[:,:count],cd.ravel()[:count],t)
            a0=fit(v[:n],p.reshape(n,-1),v[n:]).reshape(len(va),-1,2)
            a1=fit(.45*v[:n],q.reshape(n,-1),.45*v[n:]).reshape(len(va),-1,2)
            z=np.concatenate((undo(a0,a1,w),np.broadcast_to(y[:,count:].mean(0),(len(va),cd.size-count,2))),1)
            emit(name,z,uv,tick)

        for name,is_terrain in [('D06-uniform',False),('D06-convolved',True)]:
            tick=perf_counter(); ell=laplacian(cd,is_terrain)
            emit(name,convolved(v[:n],y,v[n:],ell),uv,tick)

        coarse_raw=dctn(raw/S,axes=(1,2),norm='ortho')[:,:5,:4].reshape(len(ids),-1)
        z=(coarse_raw-coarse_raw[:n].mean(0))/coarse_raw[:n].std(0).clip(.02)
        f=PCA(24,random_state=32).fit(z[:n]); z=f.transform(z)/f.explained_variance_.clip(.01)**.5
        low=dctn(y.reshape(n,*cd.shape,2),axes=(1,2),norm='ortho'); mask=np.zeros(cd.shape,bool); mask[:5,:4]=True
        for name,balance in [('C15-free',False),('C15-balanced',True)]:
            tick=perf_counter(); zz=np.c_[v,z]/np.sqrt(2); p=np.zeros((len(va),*cd.shape,2))
            for select,features in [(mask,z if balance else zz),(~mask,v if balance else zz)]:
                p[:,select]=fit(features[:n],low[:,select].reshape(n,-1),features[n:]).reshape(len(va),-1,2)
            emit(name,idctn(p,axes=(1,2),norm='ortho').reshape(len(va),-1,2),uv,tick)
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'geometry2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                     finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
