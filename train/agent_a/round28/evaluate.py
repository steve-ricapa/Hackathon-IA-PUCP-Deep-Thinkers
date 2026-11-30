"""Paired coarse/field diagnostics; no WRF enters the predictor here."""
import numpy as np
from train.agent_a.round27.baseline import DEV, S, score_mask
from train.agent_a.round27.evaluate import result


def forecast(b,grid,c):
    q=b.base.copy(); q[...,2:]+=grid.expand(c)*S[2:]; return q


def oracle(y,mean,v):
    # The oracle may choose any coefficient in the same affine prediction set.
    return mean+((y-mean)@v.T)@v


def modes(y,mean,z,v):
    t=(y-mean)@v.T; p=(z-mean)@v.T; err=np.square(t-p).sum(0); power=np.square(t).sum(0); sd=np.std(t,axis=0); sp=np.std(p,axis=0); cov=((t-t.mean(0))*(p-p.mean(0))).mean(0)
    return dict(energy_fraction=(power/np.square(y-mean).sum()).tolist(),r2_zero=(1-err/power.clip(1e-30)).tolist(),corr=(cov/(sd*sp).clip(1e-20)).tolist(),
                sd_ratio=(sp/sd.clip(1e-20)).tolist(),amplitude_bias=(p.mean(0)-t.mean(0)).tolist(),gain=(power-err).tolist())


def summarize(bank,grid,truth,pred,oracle_pred=None):
    fields={k:forecast(bank[k],grid,c) for k,c in pred.items()}; out=result(bank,fields,'CAUSAL'); raw=corrected=0.; per={}
    for k,c in pred.items():
        m=score_mask(bank[k].times); y=truth[k][m]; a=float(np.square(y).sum()); b=float(np.square(y-c[m]).sum()); raw+=a; corrected+=b; per[k]={'base':a,'after':b,'F':1-b/a}
    out.update(coarse=dict(base=raw,after=corrected,F=1-corrected/raw,by_cut=per))
    if oracle_pred is not None:
        ideal=result(bank,{k:forecast(bank[k],grid,c) for k,c in oracle_pred.items()},'ORACLE'); out['oracle']=ideal; out['rho']=out['delta']/ideal['delta'] if abs(ideal['delta'])>1e-9 else None
    return out


def strata(bank,grid,pred,speed_threshold):
    rng=np.random.default_rng(28); bins=[]; out={}; score=lambda a,n:1-np.mean(np.sqrt(a/n)/S)
    for k,c in pred.items():
        b=bank[k]; m=score_mask(b.times); t=b.hours[m]; y=b.y[m]; p=forecast(b,grid,c)[m]; u=np.square(y-b.base[m]); v=np.square(y-p); w=np.hypot(b.gfs[m,...,2],b.gfs[m,...,3]).mean((1,2)); h=b.times[m].hour.to_numpy()
        def pair(a,b):
            n=np.prod(a.shape[:-1]); aa=a.sum(tuple(range(a.ndim-1))); bb=b.sum(tuple(range(b.ndim-1))); return dict(n=int(n),base=aa.tolist(),after=bb.tolist(),delta=float(score(bb,n)-score(aa,n)))
        out[k]={'region':{n:pair(a,b) for n,a,b in zip(('west','centre','east'),np.array_split(u,3,axis=2),np.array_split(v,3,axis=2))},
               'utc':{str(j):pair(u[h==j],v[h==j]) for j in np.unique(h)},'strong_wind':pair(u[w>=speed_threshold[k]],v[w>=speed_threshold[k]]) if np.any(w>=speed_threshold[k]) else None}
        z=(t-t[0])//72; bins.append([(u[z==j].sum((0,1,2)),v[z==j].sum((0,1,2)),int((z==j).sum())*2450) for j in np.unique(z)])
    runs=[]
    for _ in range(2000):
        sample=[rows[j] for rows in bins for j in rng.integers(0,len(rows),len(rows))]; a,b,n=zip(*sample); runs.append(score(np.sum(b,0),sum(n))-score(np.sum(a,0),sum(n)))
    return dict(strata=out,interval_descriptive_72h=np.quantile(runs,[.025,.5,.975]).tolist())


def stability(a,b):
    s=np.linalg.svd(a@b.T,compute_uv=False).clip(0,1); return dict(degrees=np.degrees(np.arccos(s)).tolist(),projector_fro=float(np.sqrt(max(0,len(a)+len(b)-2*np.sum(s*s)))))
