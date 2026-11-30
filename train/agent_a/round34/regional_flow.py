"""Geometry-constrained circulation amplitudes; no pressure retrieval."""
import numpy as np
from scipy.ndimage import gaussian_filter

from .diagnostics import terrain, grad, cross, UV
from .phase import tendencies, lag_state
from .solar_geometry import solar, illumination


def geometry(s,grid):
    z=s['dem'].astype(float); la,lo=s['wrf_lats'],s['wrf_lons']; g,_,axis,m=terrain(s)
    zc=gaussian_filter(z,4,mode='nearest'); G=grad(zc,la,lo)
    yy,xx=np.meshgrid(la,lo,indexing='ij'); a=(xx-xx.mean())/np.ptp(xx)*2; b=(yy-yy.mean())/np.ptp(yy)*2
    valley=gaussian_filter(m['valley'].astype(float),2,mode='nearest')
    axis=axis*valley[...,None]; orient=axis* np.where(np.sum(axis*G,-1,keepdims=True)<0,-1,1)
    modes=np.stack((G,cross(G),orient,cross(orient),G*a[...,None],G*b[...,None]))
    # Convert to normalized output coordinates; fixed orthonormal decoder.
    gfield=grid.parts(modes/UV)[0]; u,d,v=np.linalg.svd(gfield.reshape(len(modes),-1),full_matrices=False)
    if d[-1]<d[0]*1e-8: raise ValueError('Degenerate regional basis')
    fixed=v.reshape(gfield.shape)
    generic=np.stack([f[...,None]*np.array(k) for f in (np.ones_like(a),a,b) for k in ((1,0),(0,1))])
    null=np.linalg.qr(grid.parts(generic)[0].reshape(len(generic),-1).T)[0].T.reshape(gfield.shape)
    return fixed,null,(g,yy,xx,m)


def forcing(t, gw, pack):
    g,la,lo,m=pack; sun,_,_,_=solar(t,la,lo)
    q=illumination(sun,g); temp=gw[...,1]; ux,vy=gw[...,2:].mean((1,2)).T
    speed=np.hypot(ux,vy); rh=gw[...,0].mean((1,2)); ta=temp.mean((1,2)); d,ok=tendencies(t,ta,3)
    ew=lo>=lo.mean(); ns=la>=la.mean()
    contrasts=[]; approx=[]
    for l,r in ((m['valley'],m['crest']),(ew,~ew),(ns,~ns),(m['high'],m['low'])):
        dy=temp[:,l].mean(1)-temp[:,r].mean(1); dq=q[:,l].mean(1)-q[:,r].mean(1)
        contrasts.append(dy); approx.append(dq)
    dy=np.array(contrasts).T; dq=np.array(approx).T
    # Same feature count for instantaneous and delayed inputs.
    lagged=lag_state(t,q.mean((1,2)),4.); laggedq=lag_state(t,dq,4.)
    h0=np.column_stack((sun[...,2].mean((1,2)),ux,vy,speed,ta,rh,d,ok))
    base=np.column_stack((h0,q.mean((1,2)),sun[...,:2].mean((1,2))))
    geom=np.column_stack((base,dq, dy*0))
    instant=np.column_stack((base,dq,dy))
    state=np.column_stack((h0,lagged,sun[...,:2].mean((1,2)),laggedq,dy))
    # Fixed-lag control of same dimensionality, exact t-4 or reset to present.
    from .phase import exact_index
    ix=exact_index(t,t,4); ix=np.where(ix>=0,ix,np.arange(len(t)))
    lags=np.column_stack((h0,q.mean((1,2))[ix],sun[...,:2].mean((1,2)),dq[ix],dy))
    tendency=np.column_stack((instant,dy*np.tanh(d[:,None]),dq*ux[:,None],dq*vy[:,None]))
    # Clock-matched nuisance variables in place of temperature contrasts.
    proxy=np.column_stack((q.mean((1,2))**2,ux*q.mean((1,2)),vy*q.mean((1,2)),np.tanh(d)))
    return dict(clock=np.column_stack((base,dq,proxy)),geometry=geom,now=instant,state=state,lag4=lags,hysteresis=tendency),dy


def ridge_fit(features, r, modes, lam=30.):
    u=features.mean(0); s=np.maximum(features.std(0),1e-7); q=np.column_stack((np.ones(len(features)),(features-u)/s))
    target=(r/UV).reshape(len(r),-1)@modes.reshape(len(modes),-1).T
    reg=np.eye(q.shape[1])*lam; reg[0,0]=lam/10
    return u,s,np.linalg.solve(q.T@q+reg,q.T@target)


def ridge_predict(features,modes, state):
    mu,sigma,beta=state
    q=np.column_stack((np.ones(len(features)),(features-mu)/sigma))
    return np.tensordot(q@beta,modes,axes=1)*UV


def project(r,m):
    v=m.reshape(len(m),-1); return (((r/UV).reshape(len(r),-1)@v.T)@v).reshape(r.shape)*UV
