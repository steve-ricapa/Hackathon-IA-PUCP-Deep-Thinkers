"""Coordinate-free rotations of vectors on D's grid, not displacement of indices."""
import numpy as np
from scipy.optimize import minimize
from train.agent_a.round35.circular import CALM
from train.agent_a.round35.diagnostics import UV

RANKS=(1,4,8,16,32)
REGIONS=((1,1),(2,2),(4,2),(4,4),(8,4))


def complexify(x): return x[...,0]+1j*x[...,1]


def vector(z): return np.stack((z.real,z.imag),-1)


def unit(z): return np.divide(z,np.maximum(np.abs(z),1e-12))


def projector(shape,rank,kind='cosine'):
    ny,nx=shape; j,i=np.indices(shape); y=(j+.5)/ny; x=(i+.5)/nx
    if kind=='tiles':
        a,b=REGIONS[RANKS.index(rank)]; ix=(np.floor(y*a)*b+np.floor(x*b)).astype(int)
        raw=np.eye(rank)[ix.ravel()]
    elif kind=='cosine':
        pairs=sorted(((a,b) for a in range(ny) for b in range(nx)),key=lambda q: (q[0]**2/4+q[1]**2,sum(q),q[1]))[:rank]
        raw=np.stack([(np.cos(np.pi*a*y)*np.cos(np.pi*b*x)).ravel() for a,b in pairs],1)
    else: raise ValueError(kind)
    return raw/np.sqrt(np.mean(raw**2,axis=0))


def phi(b,y):
    return np.where(np.abs(y)>=CALM,np.angle(y*np.conj(b)),0.)


class Objective:
    """Exact delta normalized SSE on full output grid, factored through P."""
    def __init__(self,b,y,g):
        self.shape=g.shape
        self.b=complexify(g.down(b)); self.y=complexify(g.down(y)); self.ok=np.abs(self.y)>=CALM
        self.f=g.apply(g.py.T,g.px.T,(b-y)/(UV**2))
        self.ky=g.py.T@g.py; self.kx=g.px.T@g.px; self.g=g

    def one(self,i,mat,coef):
        a=(mat@coef).reshape(self.shape)*self.ok[i]
        q=self.b[i]*np.exp(1j*a); d=vector(q-self.b[i]); u=self.g.apply(self.ky,self.kx,d[None])[0]/(UV**2)
        adj=self.f[i]+u; value=np.sum(d*(2*self.f[i]+u)); grad=(np.sum(adj*vector(1j*q),-1)*self.ok[i]).ravel()
        return float(value),(2*grad)@mat

    def solve(self,mat,warm=None,multi=True):
        k=mat.shape[1]; f0=np.zeros((len(self.b),k)); res=[]; grad=[]; ok=[]
        phases=phi(self.b,self.y).reshape(len(self.b),-1); ww=(np.abs(self.b)*np.abs(self.y)*self.ok).reshape(len(self.b),-1)
        for i in range(len(self.b)):
            # Radians fitted only as a deterministic start, not as the objective.
            x=ww[i,:,None]*mat; seed=np.linalg.solve(mat.T@x+np.eye(k)*.01,x.T@phases[i]);
            starts=[seed] if multi else []
            def val(a):
                q,p=self.one(i,mat,a); return q/2450,p/2450
            z=f0[i].copy(); best=val(z)[0]
            if warm is not None: starts.append(warm[i])
            if k==1:
                grid=np.linspace(-np.pi,np.pi,49); starts.append(np.array([min(grid,key=lambda a:val(np.array([a]))[0])]))
            else: starts.append(z)
            for st in starts:
                fs=minimize(val,st,method='L-BFGS-B',jac=True,options={'maxiter':125,'ftol':1e-10,'gtol':1e-6})
                if fs.fun<best:
                    best=float(fs.fun); z=fs.x
            f0[i]=z; res.append(best); grad.append(float(np.max(np.abs(val(z)[1])))); ok.append(grad[-1]<5e-4)
        return f0,dict(p95_grad=float(np.percentile(grad,95)),max_grad=float(max(grad)),converged=int(sum(ok)),hours=len(ok))

    def apply(self,mat,coef):
        a=(coef@mat.T).reshape(len(coef),*self.shape)*self.ok
        return vector(self.b*np.exp(1j*a))


def relative(z,reference):
    """Borrow absolute east as coordinate frame at low anchor speed, no forced speed."""
    frame=np.where(np.abs(reference)>=CALM,unit(reference),1+0j)
    return z*np.conj(frame),frame


def moments(p):
    # Chord prediction's norm is resultant length, not a probability of accuracy.
    m=np.minimum(1,np.abs(p)); return m,unit(p)
