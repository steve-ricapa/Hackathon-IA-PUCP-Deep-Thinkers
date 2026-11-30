"""Fixed-capacity probabilities and reliability summaries; no WRF at prediction."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp


@dataclass
class Logistic:
    mean: np.ndarray
    sd: np.ndarray
    weight: np.ndarray
    iterations: int
    grad_max: float

    def predict(self,x):
        q=np.clip((x-self.mean)/self.sd,-6,6); p=q@self.weight[1:]+self.weight[0]
        return softmax(p,axis=-1)


def fit_logistic(x,y,k,lam=.035):
    x=x.reshape(-1,x.shape[-1]).astype(float); y=y.reshape(-1)
    if len(x)!=len(y) or not len(y) or min(y)<0 or max(y)>=k: raise ValueError('Invalid class support')
    mu=x.mean(0); sd=np.maximum(x.std(0),1e-8); a=np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-6,6)))
    target=np.eye(k)[y]; reg=np.full((a.shape[1],1),lam); reg[0,0]=.002
    def loss(w):
        v=w.reshape(-1,k); z=a@v; l=logsumexp(z,axis=-1,keepdims=True); d=(np.exp(z-l)-target)/len(x)
        return float((l.ravel()-z[np.arange(len(y)),y]).mean()+.5*np.sum(reg*v*v)),(a.T@d+reg*v).ravel()
    fit=minimize(loss,np.zeros(a.shape[1]*k),method='L-BFGS-B',jac=True,options=dict(maxiter=150,gtol=2e-6,ftol=1e-10));
    err=float(np.max(np.abs(fit.jac)))
    if not np.isfinite(err) or err>2e-4: raise RuntimeError(f'Logistic not converged: {fit.message} gradient {err}')
    return Logistic(mu,sd,fit.x.reshape(-1,k),int(fit.nit),err)


def base_rates(t,event,valid,tr,by_hour):
    h=t.astype(int)%24; k=(h//3)*3; n=(valid&tr[:,None]).sum(0); p=((event&valid&tr[:,None]).sum(0)+1)/(n+2)
    if not by_hour: return np.broadcast_to(p,event.shape).copy()
    tab=[]
    for i in range(0,24,3):
        z=(tr&(k==i))[:,None]&valid; tab.append(((event&z).sum(0)+8*p)/(z.sum(0)+8))
    return np.asarray(tab)[h//3]


def binary_metrics(p,y,valid):
    p=np.clip(p[valid].astype(float),1e-8,1-1e-8); y=y[valid].astype(bool)
    if not len(y): return dict(n=0)
    j=np.argsort(-p,kind='stable'); t=np.r_[np.flatnonzero(np.diff(p[j])!=0),len(p)-1]; tp=y[j].cumsum()[t];
    ap=float(np.sum(np.diff(np.r_[0,tp])*tp/(t+1))/max(1,int(y.sum())))
    a=p>=.5; ptrue=(a&y).sum()
    reliability=[]
    for i in range(5):
        m=np.minimum(4,np.floor(p*5).astype(int))==i
        if m.any(): reliability.append(dict(n=int(m.sum()),observed=float(y[m].mean()),prob=float(p[m].mean())))
    return dict(n=len(y),events=int(y.sum()),prevalence=float(y.mean()),ap=ap,brier=float(np.mean((p-y)**2)),
        log_loss=float(-np.mean(np.log(np.where(y,p,1-p)))),precision=float(ptrue/max(1,a.sum())),recall=float(ptrue/max(1,y.sum())),
        reliability=reliability,ece=float(sum(x['n']*abs(x['observed']-x['prob']) for x in reliability)/len(y)))


def sector_metrics(p,y):
    k=p.shape[-1]; correct=np.take_along_axis(p,y[...,None],-1)[...,0]; z=p.argmax(-1)
    ok=(z<k-1)&(y<k-1); ks=k-1
    da=np.minimum((z-y)%ks,(y-z)%ks)*360/ks
    return dict(n=y.size,log_loss=float(-np.log(np.maximum(correct,1e-10)).mean()),
        brier=float(np.mean(np.sum((p-np.eye(k)[y])**2,-1))),accuracy=float(np.mean(z==y)),
        noncalm_angle=float(da[ok].mean()) if ok.any() else None, noncalm=int(ok.sum()))
