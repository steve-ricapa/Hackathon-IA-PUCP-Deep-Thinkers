"""H2: bounded effective blocking/valley/thermal mixing on one shared R27 control."""
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from .baseline import DEV,ROOT,S,score_mask,steps
from .evaluate import SEED,prior_keys,report_file,result,ridge,save_model
from .terrain_geometry import inputs,thermal_state

LO=np.array([-2.,-2.,-2.,0.,0.,-3.,1.]); HI=np.array([2.5,2.,2.,1.,1.,3.,24.])
START=np.array([.5,0.,0.,.15,.15,.2,6.]); PRIMARY='regime'


def effective(qtheta,h,mode):
    eta=np.broadcast_to(qtheta[0],len(h)) if mode=='constant' else qtheta[0]+h@qtheta[1:3]
    return .2+np.logaddexp(0,eta)


def gates(q,normal,height,cf,speed):
    local=q[:,None,None]*(.2+height/500)
    fr=np.abs(normal)/local; activity=(speed/.75).clip(0,1)
    block=(height/500).clip(0,1)*activity/(1+fr**2)
    channel=(1-block)*cf*.7*activity
    therm=(1-block-channel)*.5
    return np.stack((1-block-channel-therm,block,channel,therm),-1),fr


def component(state,b,theta,mode='physics',q=None,thermal=None,random=None):
    c=thermal_state(state['forcing'],b.hours,float(theta[6])) if mode!='instant' else state['forcing']
    if thermal is not None: c=c*thermal[:,None,None]
    q=effective(theta,state['hour'],'constant' if mode=='constant' else 'hour') if q is None else q
    H=np.full_like(state['height'],500.)*np.any(state['height']>0,axis=(1,2))[:,None,None] if mode=='hour-only' else state['height']
    weights,fr=gates(q,state['normal'],H,state['conf'],state['speed'])
    if random is not None: weights=random
    # Suppress cross-axis wind in two ways; thermal term is signed slope forcing.
    n=state['normal_axis']; p=b.base[...,2:]; cross=(p*n).sum(-1)[...,None]*n
    z=np.stack((-weights[...,1,None]*cross,-weights[...,2,None]*cross,weights[...,3,None]*c[...,None]*state['up']),-1)
    return z,dict(q=q,fr=fr,weights=weights,state=c)


def forecast(state,b,theta,mode='physics',random=None):
    z,meta=component(state,b,theta,mode,random=random); p=b.base.copy(); p[...,2:]+=z@theta[3:6]; return p,meta


def fit(bank,geos,ks,mode='physics'):
    # Fixed spatial subsample for fitting; full histories for thermal recurrence.
    from types import SimpleNamespace
    y=[(bank[k].y-bank[k].base)[score_mask(bank[k].times),2::5,2::5,2:]/S[2:] for k in ks]
    trains=[]
    for k in ks:
        b=bank[k]; g=geos[k]; j=np.s_[2::5,2::5]
        sub={n:g[n][:,j[0],j[1]] for n in ('forcing','height','normal','speed','conf')}
        sub.update(hour=g['hour'],normal_axis=g['normal_axis'][j],up=g['up'][j])
        trains.append((sub,SimpleNamespace(hours=b.hours,base=b.base[:,j[0],j[1]]),score_mask(b.times)))
    active=np.ones(7,bool)
    if mode=='constant': active[1:3]=False
    if mode=='instant': active[6]=False
    def residual(x):
        p=START.copy(); p[active]=x; out=[]
        for (g,b,m),v in zip(trains,y):
            z,_=component(g,b,p,mode); out.append(((z[m]@p[3:6])/S[2:]-v).ravel())
        return np.concatenate(out)
    def reg(x): return np.r_[residual(x),.8*(x-START[active])]
    a=least_squares(reg,START[active],bounds=(LO[active],HI[active]),max_nfev=22,ftol=5e-6)
    p=START.copy(); p[active]=a.x
    # Remove the penalty rows from the derivative before assessing identifiability.
    J=a.jac[:-len(a.x)]; sv=np.linalg.svd(J,compute_uv=False); norms=np.linalg.norm(J,axis=0); cor=J.T@J/np.outer(norms,norms).clip(1e-15)
    profile={}
    for j in range(len(a.x)):
        grid=np.unique(np.r_[np.linspace(LO[active][j],HI[active][j],5),a.x[j]])
        # Conditional loss slices, not re-optimized nuisance profiles.
        profile[str(np.flatnonzero(active)[j])]=[[float(u),float(np.square(residual(np.where(np.arange(len(a.x))==j,u,a.x))).mean())] for u in grid]
    return p,dict(singular_values=sv.tolist(),rank=int((sv>max(1e-8,sv[0]*1e-4)).sum()),condition=float(sv[0]/max(sv[-1],1e-15)),parameter_sensitivity_cosine=cor.tolist(),conditional_loss_slices=profile)


def predict(theta,gfs,times,base,static,mode='physics'):
    from types import SimpleNamespace
    from .baseline import NS
    return forecast(inputs(gfs,times,static,mode),SimpleNamespace(base=base,hours=times.asi8//NS),theta,mode)


def controls(state,b):
    # Seven free scalar coefficients, same fields and time drivers; no Fr or mixture constraints.
    w=state['hour']; f=state['height']/500; n=state['normal_axis']; uv=b.base[...,2:]; cross=np.sum(uv*n,-1)[...,None]*n; c=thermal_state(state['forcing'],b.hours,6.)
    o=state['up']; s=state['speed']; nx=state['conf']
    return np.stack((f[...,None]*cross, nx[...,None]*cross, (c[...,None]*o), (state['forcing'][...,None]*o),
                     w[:,0,None,None,None]*f[...,None]*cross,w[:,1,None,None,None]*f[...,None]*cross,
                     (s[...,None]/4)*nx[...,None]*cross),-1)


def oracle(state,b,theta,kind):
    """Small oracle: choose q and 3 bounded responses per UTC episode, or local smooth nodes."""
    qbase=effective(theta,state['hour'],'hour'); residual=(b.y[...,2:]-b.base[...,2:])/S[2:]; m=score_mask(b.times)
    z=np.stack([component(state,b,theta,q=qbase*v)[0] for v in (.25,1.,4.)]); scaled=z/S[None,None,None,None,2:,None]
    q=b.base.copy(); dt=steps(b.hours); h=b.hours; windows=np.split(np.arange(len(h)),np.flatnonzero((dt[1:]>1)|(np.diff(h//(24 if kind=='episode' else 6))!=0))+1); coeff=[]
    groups=[]
    for ix in windows:
        if not m[ix].any(): continue
        i=ix[m[ix]]; y=residual[i].ravel(); choice=[]
        for j in range(len(z)):
            x=scaled[j,i].reshape(-1,3); x0=np.r_[x,np.eye(3)*.2]; y0=np.r_[y,np.zeros(3)]
            from scipy.optimize import lsq_linear
            w=lsq_linear(x0,y0,bounds=([0,0,-3],[1,1,3]),method='bvls').x
            choice.append((float(np.square(y-x@w).sum()),j,w))
        _,j,w=min(choice,key=lambda v:v[0]); coeff.append([int(h[ix[0]]),j,*w.tolist()]); groups.append((ix,z[j,ix]@w))
    for g,(ix,v) in enumerate(groups):
        if kind!='episode':
            # Convex cross-fade of neighboring restricted node responses; no blending across gaps.
            i=len(ix); r=np.clip((np.arange(i)+.5)/max(i,1),0,1)
            if g and h[ix[0]]-h[groups[g-1][0][-1]]==1:
                qj=coeff[g-1][1]; wj=coeff[g-1][2:]; a=np.maximum(0,.5-r)[:,None,None,None]
                v=(1-a)*v+a*(z[qj,ix]@wj)
            if g+1<len(groups) and h[groups[g+1][0][0]]-h[ix[-1]]==1:
                qj=coeff[g+1][1]; wj=coeff[g+1][2:]; a=np.maximum(0,r-.5)[:,None,None,None]
                v=(1-a)*v+a*(z[qj,ix]@wj)
        q[ix,...,2:]+=v
    return q,coeff


def run(bank,r14,audit=False):
    tick=perf_counter(); g={k:inputs(b.gfs,b.times,b.static) for k,b in bank.items()}; causal={}; oracle_rows={}; meta={}; example=None; rng=np.random.default_rng(SEED)
    for k,b in bank.items():
        ks=prior_keys(k)
        if not ks: continue
        p,i=fit(bank,g,ks); pack,record=save_model(ROOT/'h2'/f'{k}.npz',dict(theta=p),audit); p=pack['theta']; q,d=forecast(g[k],b,p)
        changed=b.gfs.copy(); changed[17:]+=500.; np.testing.assert_allclose(predict(p,changed,b.times,b.base,b.static)[0][:17],q[:17],atol=1e-10)
        causal.setdefault(PRIMARY,{})[k]=q
        meta[k]=dict(theta=p.tolist(),identify=i,model=record,train={j:[str(bank[j].times[0]),str(bank[j].times[-1])] for j in ks},q_median=float(np.median(d['q'])),gate_mean=d['weights'].mean((0,1,2)).tolist())
        if k not in DEV: continue
        for name,mode in [('q-constant','constant'),('without-memory','instant'),('hour-only-q','hour-only')]:
            th,_=fit(bank,g,ks,mode); causal.setdefault(name,{})[k]=forecast(g[k],b,th,mode)[0]
        for mode in ('isotropic','reverse','rotate','flat'):
            causal.setdefault(mode,{})[k]=forecast(inputs(b.gfs,b.times,b.static,mode),b,p)[0]
        # Random draws use only previously available gates and preserve their joint distribution.
        j=ks[-1]; _,gd=component(g[j],bank[j],p); random=gd['weights'][rng.integers(len(gd['weights']),size=len(q))]
        causal.setdefault('random-gates',{})[k]=forecast(g[k],b,p,random=random)[0]
        xx=[]; yy=[]
        for j in ks:
            t=bank[j]; m=score_mask(t.times); z=controls(g[j],t)[m,2::5,2::5]; xx.append((z/S[None,None,None,2:,None]).reshape(-1,7)); yy.append(((t.y-t.base)[m,2::5,2::5,2:]/S[2:]).ravel())
        X=np.concatenate(xx); Y=np.concatenate(yy); pstat=b.base.copy(); pstat[...,2:]+=controls(g[k],b)@ridge(X,Y,12.); causal.setdefault('equal-capacity',{ })[k]=pstat
        for kind in ('episode','smooth-6h'):
            f,z=oracle(g[k],b,p,kind); oracle_rows.setdefault(kind,{})[k]=f; meta[k]['nodes_'+kind]=z
        if example is None: example=(b,g[k],q,d)
        print('H2 finished',k,flush=True)
    figures=() if audit else plot(example)
    payload=dict(causal={n:result(bank,{k:p[k] for k in DEV},'CAUSAL') for n,p in causal.items() if n!='random-gates'},
                 controls={'random-gates':result(bank,causal['random-gates'],'CONTROL')},
                 early=result(bank,{k:causal[PRIMARY][k] for k in ('E0','E1')},'CAUSAL'),oracles={n:result(bank,p,'ORACLE') for n,p in oracle_rows.items()},
                 r14_historical=result(bank,{k:r14[k] for k in DEV},'CONTROL'),parameters=meta)
    report_file('terrain_state',payload,audit,perf_counter()-tick,figures=figures); return payload,causal[PRIMARY]


def plot(example):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    b,g,q,d=example; n=np.flatnonzero(score_mask(b.times))[0]; fig,ax=p.subplots(2,3,figsize=(11,8),layout='constrained')
    for i,(z,title,unit) in enumerate([(g['height'][n],'Barrera aguas arriba','m'),(g['conf'][n],'Confianza del eje de valle','0–1'),(d['weights'][n,...,1],'Peso de bloqueo','0–1'),(d['state'][n],'Proxy térmico con memoria','adim.')]):
        im=ax.flat[i].imshow(z,origin='lower',cmap='RdBu_r' if i==3 else 'viridis'); ax.flat[i].set_title(title); fig.colorbar(im,ax=ax.flat[i],label=unit)
    xx,yy=np.meshgrid(np.arange(q.shape[2]),np.arange(q.shape[1])); step=np.s_[::4,::4]; a=g['axis']; ax.flat[1].quiver(xx[step],yy[step],a[step][...,0],a[step][...,1],color='white',pivot='mid')
    v=q[n,...,2:]-b.base[n,...,2:]; ax.flat[4].quiver(xx[step],yy[step],v[step][...,0],v[step][...,1]); ax.flat[4].set_title('Corrección U/V causal'); ax.flat[5].plot(b.times,d['q'],color='tab:blue'); ax.flat[5].set(title='q efectivo horario',ylabel='m/s · parámetro latente'); ax.flat[5].tick_params(axis='x',rotation=25)
    fig.savefig(ROOT/'h2.png',dpi=130); p.close(fig); return ('h2.png',)


if __name__=='__main__':
    from .run import one
    one('terrain_state')
