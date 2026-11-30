"""Auditable supervised transfer and structured shrinkage on purged prefixes."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation8 import fit


def online(x,y,q,mode):
    n,d=x.shape; b=np.zeros((d,y.shape[1])); rng=np.random.default_rng(32)
    radius=np.square(x).mean(1); order=np.argsort(radius,kind='stable')
    for ep in range(16):
        if mode in ('aligned','blocks'):
            a,c=np.array_split(np.arange(n),2)
            g=[x[i].T@(x[i]@b-y[i])/len(i) for i in (a,c)]
            if mode=='aligned':
                ip=min((g[0]*g[1]).sum(),0)
                g=[g[0]-ip*g[1]/max(np.square(g[1]).sum(),1e-9),
                   g[1]-ip*g[0]/max(np.square(g[0]).sum(),1e-9)]
            b-=.15*((g[0]+g[1])/2+.1*b)
        else:
            shuffled=rng.permutation(n)
            for i in np.array_split(order if mode=='curriculum' and ep<4 else shuffled,12):
                b-=.025*(x[i].T@(x[i]@b-y[i])/len(i)+.1*b)
    return q@b


def tutor(x,y,q,use):
    make=lambda z:np.c_[z,.35*np.square(z)]
    v=make(x); v-=v.mean(0); u=make(q)-make(x).mean(0)
    g=v.T@v/len(x); rhs=v.T@y/len(x)
    if use:
        an=np.linspace(0,len(x)-1,min(len(x),192),dtype=int); a=x[an]
        ker=lambda z:np.exp(-cdist(z,a,'sqeuclidean')/(2*x.shape[1]))
        c=solve(ker(a)+np.eye(len(a)),y[an],assume_a='pos')
        rows=[]; jac=[]
        for j in range(min(12,x.shape[1])):
            dd=np.zeros_like(v); dd[:,j]=1; dd[:,x.shape[1]+j]=.7*x[:,j]
            jteacher=(ker(x)*(a[None,:,j]-x[:,None,j])/x.shape[1])@c
            rows.append(dd); jac.append(jteacher)
        aa,bb=np.concatenate(rows),np.concatenate(jac)
        g+=.25*aa.T@aa/len(aa); rhs+=.25*aa.T@bb/len(aa)
    return u@solve(g+.15*np.eye(len(g)),rhs,assume_a='pos')


def cca(x,y,q,whiten):
    m=x.T@y/len(x)
    if whiten:
        e,v=eigh(y.T@y/len(y)+.15*np.eye(y.shape[1])); m=(m@v)/e**.5
    u=np.linalg.svd(m,full_matrices=False)[0][:,:8]
    return fit(x@u,y,q@u)


def heavy(x,y,q,use):
    g=x.T@x/len(x); rhs=x.T@y/len(x); d=len(g); w=np.ones(d)
    for _ in range(6 if use else 1):
        b=solve(g+.15*np.diag(w),rhs,assume_a='pos')
        energy=np.square(b).mean(1); scale=max(np.median(energy),1e-8)
        w=(4*scale/(3*scale+energy)).clip(.08,2)
    return q@b


def robust_basis(x,y,q,use):
    field=y.copy(); rank=12
    for _ in range(4 if use else 1):
        v=PCA(rank,random_state=32,svd_solver='randomized').fit(field).components_.T
        r=y-(y@v)@v.T
        eps=np.quantile(np.abs(r),.9)
        sparse=np.sign(r)*np.maximum(np.abs(r)-eps,0)
        field=y-sparse
    return fit(x,y@v,q)@v.T+fit(.35*x,sparse,.35*q)


def smoke():
    rng=np.random.default_rng(32); x=rng.normal(size=(40,16)); y=rng.normal(size=(40,16)); q=x[:2]
    for f in (lambda a:online(x,y,a,'aligned'),lambda a:tutor(x,y,a,True),lambda a:cca(x,y,a,True),
              lambda a:heavy(x,y,a,True),lambda a:robust_basis(x,y,a,True)):
        a=f(q); assert a.shape==(2,16) and np.isfinite(a).all()
        np.testing.assert_allclose(a[:1],f(q[:1]),atol=1e-12)


def main():
    smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds={},{}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03); p=PCA(24,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        a,b=[p.transform((v-mu)/sd)/p.explained_variance_.clip(.01)**.5 for v in (x,q)]; b-=a.mean(0); a-=a.mean(0)
        yp=PCA(16,random_state=32,svd_solver='randomized').fit(y); z=yp.transform(y); z-=z.mean(0); ym=y.mean(0)
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        arms={'I03':(online,'blocks','aligned'),'I12':(online,'random','curriculum'),'F04':(tutor,False,True),
              'F05':(cca,False,True),'D10':(heavy,False,True),'H10':(robust_basis,False,True)}
        for id_,(fn,control,candidate) in arms.items():
            for name,flag in [(id_+'-base',control),(id_+'-new',candidate)]:
                tick=perf_counter()
                coef=fn(a,y-ym,b,flag)+ym if id_=='H10' else yp.inverse_transform(fn(a,z,b,flag))
                p=off[...,2:]+Grid.apply(qy,qx,coef.reshape(len(va),*grid.shape,2))*S[2:]
                f=ref.astype(float); f[...,2:]+=.25*grid.parts(p-f[...,2:])[0]
                ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
                rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                     regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                     episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
                seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'transfer2.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                     finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
