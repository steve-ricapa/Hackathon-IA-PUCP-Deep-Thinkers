"""Absolute-vector experts and strictly separate oracle selection."""
from dataclasses import dataclass

import numpy as np
from .regional import climatology,fit_ridge,Ridge
from .classifiers import fit_logistic
from .circular import expectation,sector,speed
from .events import lookup,reduce


@dataclass
class Expert:
    w: np.ndarray
    counts_hours: np.ndarray

    def predict(self,x):
        return np.einsum('...f,fkc->...kc',x,self.w,optimize=True)


def fit_experts(z,y,tr,lab,classes,lam=.15):
    if y.shape[:-1]!=lab.shape: raise ValueError('Wrong label shape')
    keys=np.broadcast_to(np.arange(len(tr))[:,None,None],lab.shape)[tr].ravel()
    x=z[tr].reshape(-1,z.shape[-1]); r=y[tr].reshape(-1,2); a=lab[tr].ravel(); weights=[]; counts=[]
    for k in range(classes):
        ok=a==k; count=len(np.unique(keys[ok])); counts.append(count)
        if not count:
            weights.append(np.zeros((x.shape[1],2))); continue
        u=x[ok].astype(float); v=r[ok].astype(float); mat=u.T@u
        pen=np.eye(mat.shape[0])*len(u)*(lam+3/max(1,count)); pen[0,0]*=.12
        weights.append(np.linalg.solve(mat+pen,u.T@v)*(count/(count+12)))
    return Expert(np.stack(weights,axis=1),np.array(counts))


def design(t,x,y,tr,test):
    m=y.shape[1:-1]; h=t.astype(int)%24
    cl=climatology(t,y,tr); r=y-cl[h]
    flat=lambda q:q.reshape(-1,q.shape[-1]); q=fit_ridge(flat(x[tr]),flat(r[tr]),.12)
    def feat(x):
        v=np.clip((x-q.mean)/q.sd,-5,5); return np.concatenate((np.ones((*v.shape[:-1],1),dtype='float32'),v.astype('float32')),-1)
    return cl,q,r,feat


def evaluate_family(t,x,y,tr,test,obs,repo):
    m=repo['mask']; cl,glob,r,feat=design(t,x,y,tr,test)
    idx=np.flatnonzero(tr|test); labidx=np.flatnonzero(test[idx]); f=feat(x[idx]); f0=f[labidx]; tr0=tr[idx]
    raw_pred=glob.predict(x[idx]); base=cl[t[test].astype(int)%24]+raw_pred[labidx]; rr=r[idx]-raw_pred
    gatex=repo['tile_hodo']; tx=gatex[test]; report={}; output={'local_global':base}; packed=None
    contracts=[('event',obs['event'].astype(int),2),('event_sense',np.where(obs['event'],1+(obs['sense']>0),0),3),
               ('rotation',obs['rotclass'],5),('sector4',obs['sector4'],5),('sector8',obs['sector8'],9),
               ('speedbin',np.digitize(obs['speed'],[.3,1.,2.5,4.]),5)]
    contracts += [('sector4_speed',np.where(obs['sector4']>=4,8,obs['sector4']*2+(obs['speed']>=2)),9),
                  ('event_sense_sector',np.where(obs['event'],1+obs['sector4']+4*(obs['sense']>0),0),9)]
    for name,tilelab,k in contracts:
        fit_tr=tr & (obs['available'].any(1) if name in ('event','event_sense','rotation','event_sense_sector') else True)
        clx=fit_logistic(gatex[fit_tr],tilelab[fit_tr],k)
        ex=fit_experts(f,rr,tr0&fit_tr[idx],tilelab[idx][:,m],k)
        fields=ex.predict(f0)+base[...,None,:]; p=clx.predict(tx)
        pv=p[:,m]; true=tilelab[test]
        pred=expectation(pv,fields); output[name+'_soft']=pred
        choice=np.eye(k)[true][:,m]; o=expectation(choice,fields)
        if name in ('event','event_sense','rotation','event_sense_sector'):
            o=np.where(obs['available'][test][:,m,None],o,base)
        output[name+'_oracle']=o
        output[name+'_map']=expectation(np.eye(k)[p.argmax(-1)][:,m],fields)
        report[name]=dict(hours_per_state=ex.counts_hours.tolist(),iterations=clx.iterations,grad_max=clx.grad_max)
        if name in ('sector4','sector8'):
            from .classifiers import sector_metrics
            report[name]['probability']=sector_metrics(p,true)
        if name=='sector4':
            packed=dict(cl=cl,ridge_mean=glob.mean,ridge_sd=glob.sd,ridge_w=glob.w,gate_mean=clx.mean,gate_sd=clx.sd,
                        gate_w=clx.weight,expert_w=ex.w)
    # Previous state is derived from GFS only. Targets remain final WRF sectors.
    old,ok=lookup(t,repo['region_wind'],3); a=sector(old,4); a=np.where(ok[:,None],a,5)
    px=np.concatenate((gatex,np.eye(6)[a]),-1); trm=fit_logistic(px[tr],obs['sector4'][tr],5)
    sec=packed
    fields=Expert(sec['expert_w'],np.empty(0)).predict(f0)+base[...,None,:]
    output['sector4_transition']=expectation(trm.predict(px[test])[:,m],fields)
    from .classifiers import sector_metrics
    report['sector4_transition']=dict(probability=sector_metrics(trm.predict(px[test]),obs['sector4'][test]),grad_max=trm.grad_max)
    # The V sign/excess-speed head uses the conditional mean of V, not product of marginals.
    st=(y[...,1]>=0).astype(int); clv=fit_logistic(x[tr],st[tr],2)
    vpe=fit_experts(f,rr,tr0,st[idx],2).predict(f0)+base[...,None,:]; prob=clv.predict(x[test]);
    v_pred=expectation(prob,vpe)
    output['v_sign_specialist']=np.stack((base[...,0],v_pred[...,1]),-1)
    output['v_sign_joint_uv']=v_pred
    output['v_sign_oracle']=np.stack((base[...,0],expectation(np.eye(2)[st[test]],vpe)[...,1]),-1)
    # One partially shared, smoothly contracted afternoon head relative to the same global field.
    h=repo['pm'][idx]; pm=(h>=.45).astype(int); d=fit_experts(f,rr,tr0,pm,2)
    output['afternoon_shared']=base+.5*h[labidx,...,None]*d.predict(f0)[...,1,:]
    return output,report,packed


def reload_sector4(times,repo,state):
    from .classifiers import Logistic
    x=repo['hodo']; q=Ridge(state['ridge_mean'],state['ridge_sd'],state['ridge_w']); reg=q.predict(x)
    f=np.clip((x-q.mean)/q.sd,-5,5); f=np.concatenate((np.ones((*f.shape[:-1],1),dtype='float32'),f.astype('float32')),-1)
    d=Expert(state['expert_w'],np.empty(0)).predict(f)
    z=Logistic(state['gate_mean'],state['gate_sd'],state['gate_w'],0,0).predict(repo['tile_hodo'])[:,repo['mask']]
    return state['cl'][times.astype(int)%24]+reg+expectation(z,d)
