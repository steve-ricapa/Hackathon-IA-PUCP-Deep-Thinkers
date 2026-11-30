"""Numerically equivalent to R13 RRR, via Cholesky whitening and thin SVD."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd


def ridge_parts(x,y,alpha):
    if alpha<=0 or len(x)!=len(y): raise ValueError('Require positive ridge and paired samples')
    l=cholesky(x.T@x+len(x)*alpha*np.eye(x.shape[1]),lower=True)
    m=solve_triangular(l,x.T@y,lower=True)
    u,s,v=svd(m,full_matrices=False,check_finite=False)
    full=solve_triangular(l.T,m,lower=False)
    return full,v,s,solve_triangular(l.T,u*s,lower=False)


def eof(y,n=32):
    # Thin row Gram to avoid constructing an output-by-output covariance.
    from scipy.linalg import eigh
    m=len(y); val,u=eigh(y@y.T,subset_by_index=(max(0,m-n),m-1),check_finite=False)
    use=val>max(1e-14,val[-1]*1e-13); val=val[use][::-1]
    v=(u[:,use][:,::-1].T@y)/np.sqrt(val[:,None]); return v,np.sqrt(val)


def fit(x,y,a,need_pls=True):
    mean=y.mean(0); z=y-mean; full,v,s,left=ridge_parts(x,z,a)
    w,t=eof(z); models={'ridge':(full,None,s),'rrr':(left,v,s),'eof':(full@w.T,w,t)}
    if need_pls:
        from train.agent_a.round10.pls import coordinates
        # Recover linear map to deflated PLS scores by transforming an identity matrix.
        _,trans,_=coordinates(x,np.eye(x.shape[1]),z,32); models['pls']=trans
    return mean,models


def estimator(x,y,mean,models,method,k,alpha):
    if method=='pls':
        from scipy.linalg import solve
        t=models['pls'][:,:k]; z=x@t; s=z.std(0).clip(1e-8); t=t/s; z=z/s
        B=solve(z.T@z+len(x)*alpha*np.eye(z.shape[1]),z.T@(y-mean),assume_a='pos'); v=np.linalg.svd(B,full_matrices=False)[2]
        return t@B,v
    coef,v,_=models[method]
    return (coef,None) if v is None else (coef[:,:k]@v[:k],v[:k])
