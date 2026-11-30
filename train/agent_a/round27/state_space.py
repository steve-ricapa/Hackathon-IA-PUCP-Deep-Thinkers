"""Reduced Gaussian forecasts and forward observation update using solves."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .baseline import steps


def psd(x):
    x=(x+x.T)*.5; val,v=np.linalg.eigh(x); return (v*val.clip(1e-7))@v.T


def contract(a):
    rho=float(max(abs(np.linalg.eigvals(a)))); return a*min(1.,.985/max(1e-12,rho))


def propagate(a,q,dt):
    if dt<1 or dt!=int(dt): raise ValueError('positive whole hours required')
    A=np.eye(len(a)); Q=np.zeros_like(q)
    for _ in range(int(dt)):
        Q=a@Q@a.T+q; A=a@A
    return A,Q


def update(m,p,h,r,y,active=True):
    e=y-h@m; s=h@p@h.T+r; f=cho_factor(s,lower=True)
    u=cho_solve(f,e); k=cho_solve(f,h@p).T if active else np.zeros((len(m),len(y)))
    j=np.eye(len(m))-k@h; post=j@p@j.T+k@r@k.T
    return m+k@e,(post+post.T)*.5,float(e@u),e


def filter_forward(a,q,h,r,g,hours,p0,mode='update',surprise=None):
    dt=steps(hours); m=np.zeros(len(a)); p=p0.copy(); prior=[]; post=[]; cov=[]; pcov=[]; nis=[]; innovation=[]
    mats={n:propagate(a,q,int(n)) for n in np.unique(dt)}
    for i,n in enumerate(dt):
        if i:
            f,w=mats[n]; m=f@m; p=f@p@f.T+w
        prior.append(m); pcov.append(p); y=g[i] if surprise is None else h@m+surprise[i]
        m,p,j,v=update(m,p,h,r,y,mode!='no-update'); post.append(m); cov.append(p); nis.append(j); innovation.append(v)
    return tuple(np.asarray(z) for z in (prior,post,cov,pcov,nis,innovation))


def rts(a,q,hours,prior,post,cov,pcov):
    dt=steps(hours); ms=post.copy()
    for i in range(len(hours)-2,-1,-1):
        f,_=propagate(a,q,dt[i+1]); j=cho_solve(cho_factor(pcov[i+1],lower=True),f@cov[i]).T
        ms[i]+=j@(ms[i+1]-prior[i+1])
    return ms


def observable(a,h,r,L=12):
    from scipy.linalg import solve_triangular
    r=np.linalg.cholesky(r); out=[]; f=np.eye(len(a))
    for _ in range(L):
        out.append(solve_triangular(r,h@f,lower=True)); f=f@a
    return np.vstack(out)
