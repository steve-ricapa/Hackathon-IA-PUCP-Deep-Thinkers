"""H3: joint GFS/residual LDS. Only GFS is observed in the predictor."""
from time import perf_counter

import numpy as np

from train.agent_a.round16.operators import Grid
from .baseline import DEV,ROOT,S,score_mask,steps
from .evaluate import SEED,prior_keys,report_file,result,ridge,save_model
from .state_space import contract,filter_forward,observable,psd,rts

DIMENSIONS=(4,8,16,32); PRIMARY='filter/16'


def eof(x,d,seed=SEED):
    r=np.random.default_rng(seed).normal(size=(x.shape[1],d+12)); p=np.linalg.qr(x@r,mode='reduced')[0]
    for _ in range(2): p=np.linalg.qr(x@(x.T@p),mode='reduced')[0]
    _,_,v=np.linalg.svd(p.T@x,full_matrices=False); return v[:d]


def encoding(train,sep=False):
    shapes=train[0].y.shape[1:]; x=np.concatenate([b.gfs.reshape(len(b.gfs),-1) for b in train]).astype('float64'); e=np.concatenate([((b.y-b.base)/S).reshape(len(b.y),-1) for b in train]); mu=x.mean(0); sd=x.std(0).clip(.2); x=(x-mu)/sd
    if sep:
        v=np.zeros((16,e.shape[1]));
        for ch in range(4): v[4*ch:4*ch+4,ch::4]=eof(e[:,ch::4],4,SEED+ch)
    else: v=eof(e,32)
    return dict(xmean=mu,xscale=sd,G=eof(x,12),C=v),shapes


def gfs_scores(state,gfs): return ((gfs.reshape(len(gfs),-1)-state['xmean'])/state['xscale'])@state['G'].T


def lagged(g,hours):
    cols=[g];
    for lag in (1,2,3):
        i=np.searchsorted(hours,hours-lag).clip(0,len(g)-1); ok=hours[i]==hours-lag; cols.extend((g[i]*ok[:,None],ok[:,None]))
    return np.column_stack(cols)


def fit(train,encoding,d):
    en={**encoding,'C':encoding['C'][:d]}; C=en['C']; G=[]; Z=[]; prev=[]; now=[]; lags=[]
    for b in train:
        g=gfs_scores(en,b.gfs); z=((b.y-b.base)/S).reshape(len(g),-1)@C.T; a=np.column_stack((z,g)); i=np.flatnonzero(np.diff(b.hours)==1)
        prev.append(a[i]); now.append(a[i+1]); G.append(g); Z.append(z); lags.append(lagged(g,b.hours))
    x=np.concatenate(prev); y=np.concatenate(now); gs=np.concatenate(G); zs=np.concatenate(Z)
    sd=np.concatenate((zs,gs),1).std(0).clip(.1); x=x/sd; y=y/sd; g=gs/sd[d:]; z=zs/sd[:d]; q=np.concatenate((z,g),1); reg=.05*len(x)
    A=contract(ridge(x,y,reg).T); E=y-x@A.T; Q=psd(.9*(E.T@E)/len(E)+.1*np.diag(np.mean(E**2,0))); P0=psd(q.T@q/len(q)); H=np.eye(len(sd))[d:]; R=np.eye(len(sd)-d)*.005
    stat=ridge(np.column_stack((np.ones(len(g)),g)),z,.05*len(g)); X=np.concatenate(lags); scales=np.repeat(sd[d:][None,:],1,axis=0).ravel(); lagscale=np.r_[scales,np.tile(np.r_[scales,1.],3)]
    lag_ridge=ridge(np.column_stack((np.ones(len(X)),X/lagscale)),z,.05*len(z)); dmd=ridge(np.column_stack((x[:,:d],y[:,d:])),y[:,:d],reg).T; dmd[:,:d]=contract(dmd[:,:d])
    return dict(**en,scale=sd,A=A,Q=Q,P0=P0,H=H,R=R,static=stat,lag=lag_ridge,lagscale=lagscale,dmd=dmd)


def decode(b,z,state):
    out=b+(z@state['C']).reshape(b.shape)*S; out[...,0]=out[...,0].clip(0,100); return out


def predict(state,gfs,hours,base,mode='filter'):
    g=gfs_scores(state,gfs); C=state['C']; d=len(C); sd=state['scale']; x=g/sd[d:]
    out=None
    if mode in ('filter','no-update','history-only','delayed-innovation'):
        args=[state[k] for k in ('A','Q','H','R')]; A,Q,H,R=args
        if mode=='delayed-innovation':
            # Causal negative control: take an older innovation, not a future shuffle.
            temp=filter_forward(*args,x,hours,state['P0']); loc=np.searchsorted(hours,hours-24).clip(0,len(x)-1)
            old=np.where((hours[loc]==hours-24)[:,None],temp[-1][loc],0.)
        else: old=None
        out=filter_forward(*args,x,hours,state['P0'],mode,surprise=old)
        w=out[0 if mode=='history-only' else 1][:,:d]
    elif mode=='now': w=np.column_stack((np.ones(len(x)),x))@state['static']
    elif mode=='ridge-lags': w=np.column_stack((np.ones(len(x)),lagged(g,hours)/state['lagscale']))@state['lag']
    elif mode=='dmdc':
        u=state['dmd']; a=u[:,:d]; w=[]; v=np.zeros(d); powers={int(n):np.linalg.matrix_power(a,int(n)) for n in np.unique(steps(hours))}
        for t,n in enumerate(steps(hours)): v=powers[n]@v+u[:,d:]@x[t]; w.append(v)
        w=np.stack(w)
    elif mode=='persistence':
        v=np.column_stack((np.ones(len(x)),x))@state['static']; w=np.r_[np.zeros_like(v[:1]),v[:-1]]*(steps(hours)[:,None]==1)
    else: raise ValueError(mode)
    z=w*sd[:d]; return decode(base,z,state),z,out


def posterior_oracle(st,b,z):
    d=len(st['C']); n=len(st['A']); g=gfs_scores(st,b.gfs)/st['scale'][d:]; z=z/st['scale'][:d]; x=np.column_stack((z,g)); H=np.eye(n)
    # Diagnostic offline smoothing with noisy proxy z derived from WRF across this fold.
    R=np.diag(np.r_[np.full(d,.1),np.full(n-d,.005)]); args=(st['A'],st['Q'],H,R,x,b.hours,st['P0'])
    a,m,p,f,_,_=filter_forward(*args); zz=rts(*args[:2],b.hours,a,m,p,f)[:,:d]*st['scale'][:d]
    return decode(b.base,zz,st)


def skill(st,b,z,zhat,out):
    d=len(z[0]); m=score_mask(b.times); c=out[2]; nis=out[-2]; e=out[-1]; A,H,R=[st[k] for k in ('A','H','R')]; obs=observable(A,H,R)[:,:d]
    sv=np.linalg.svd(obs,compute_uv=False)
    gram=obs.T@obs; ev=min(np.linalg.eigvalsh(c).min(),np.linalg.eigvalsh(st['Q']).min(),np.linalg.eigvalsh(R).min()); assert ev>=-1e-9
    jj=np.diff(b.hours)==1; ea=e[:-1][jj]; eb=e[1:][jj]; ea-=ea.mean(0); eb-=eb.mean(0)
    ac=(ea*eb).sum(0)/np.sqrt((ea*ea).sum(0)*(eb*eb).sum(0)).clip(1e-12)
    return dict(rank=int((sv>max(sv[0]*1e-4,1e-10)).sum()),condition=float(sv[0]/max(sv[-1],1e-14)),singular_values=sv.tolist(),gramian_eigenvalues=np.linalg.eigvalsh(gram).tolist(),
         nis_mean=float(nis[m].mean()),nis_p95=float(np.quantile(nis[m],.95)),innovation_mean=e.mean(0).tolist(),innovation_cov=np.cov(e.T).tolist(),innovation_lag1=ac.tolist(),
         min_cov_eigenvalue=float(ev),rho=float(max(abs(np.linalg.eigvals(A)))),modal_r2=(1-np.square(z[m]-zhat[m]).sum(0)/np.square(z[m]-z[m].mean(0)).sum(0).clip(1e-10)).tolist())


def scales(b,q):
    m=score_mask(b.times); e=(b.y[m]-b.base[m])[...,2:]; f=(b.y[m]-q[m])[...,2:]; out={}
    for km in (9,15,27):
        g=Grid(b.static,km); a=g.parts(e); p=g.parts(f); out[km]=[np.sum((u*u-v*v),axis=(0,1,2)).tolist() for u,v in zip(a,p)]
    return out


def run(bank,audit=False):
    tick=perf_counter(); caus={}; orac={}; info={}; costs={}; example=None
    def put(dst,name,k,q): dst.setdefault(name,{})[k]=q
    for k,b in bank.items():
        ks=prior_keys(k)
        if not ks: continue
        train=[bank[j] for j in ks]; en,_=encoding(train); info[k]={}
        for d in DIMENSIONS:
            a=perf_counter(); model=fit(train,en,d); state,meta=save_model(ROOT/'h3'/f'{k}-{d}.npz',model,audit); z=((b.y-b.base)/S).reshape(len(b.y),-1)@state['C'].T
            fit_time=perf_counter()-a; a=perf_counter(); q,zhat,out=predict(state,b.gfs,b.hours,b.base); t=perf_counter()-a
            alt=b.gfs.copy(); alt[17:]+=500; np.testing.assert_allclose(predict(state,alt,b.hours,b.base)[0][:17],q[:17],atol=1e-9,rtol=0)
            put(caus,f'filter/{d}',k,q); costs.setdefault(str(d),[]).append([fit_time,t]); ideal=decode(b.base,z,state); put(orac,f'projection/{d}',k,ideal)
            info[k][str(d)]=dict(**skill(state,b,z,zhat,out),model=meta,train={j:[str(bank[j].times[0]),str(bank[j].times[-1])] for j in ks},
                         oracle_uv_sse_bands=scales(b,ideal) if k in DEV else {},causal_uv_sse_bands=scales(b,q) if k in DEV else {})
            if k in DEV and d==16:
                for name in ('no-update','history-only','delayed-innovation','now','ridge-lags','dmdc','persistence'):
                    put(caus,name+'/16',k,predict(state,b.gfs,b.hours,b.base,name)[0])
                put(orac,'offline-smoother/16',k,posterior_oracle(state,b,z)); random=np.random.default_rng(SEED+1).normal(size=(state['C'].shape[1],d)); C=np.linalg.qr(random,mode='reduced')[0].T
                rv=((b.y-b.base)/S).reshape(len(b.y),-1)@C.T; put(orac,'random-basis/16',k,decode(b.base,rv,{**state,'C':C})); se,_=encoding(train,True); se=fit(train,se,16); put(caus,'separate/16',k,predict(se,b.gfs,b.hours,b.base)[0]); zout=((b.y-b.base)/S).reshape(len(b.y),-1)@se['C'].T; put(orac,'separate-projection/16',k,decode(b.base,zout,se))
                if example is None: example=(b,state,z,zhat,out,info[k][str(d)])
        print('H3 finished',k,flush=True)
    figures=() if audit else plot(example); payload=dict(causal={n:result(bank,{k:p[k] for k in DEV},'CAUSAL') for n,p in caus.items()},
         early={n:result(bank,{k:p[k] for k in ('E0','E1')},'CAUSAL') for n,p in caus.items() if 'E0' in p},
         oracles={n:result(bank,{k:p[k] for k in DEV},'ORACLE') for n,p in orac.items()},state=info)
    report_file('assimilation',payload,audit,perf_counter()-tick,figures=figures,extras={'seconds_by_dimension_fit_predict':costs} if not audit else None)
    return payload,caus[PRIMARY]


def plot(example):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    b,st,z,zh,out,inf=example; fig,ax=p.subplots(2,3,figsize=(12,8),layout='constrained'); h=b.hours-b.hours[0]; j=np.r_[True,np.diff(h)==1]; s=out[2][:,0,0]**.5*st['scale'][0]
    ax[0,0].plot(h,np.where(j,zh[:,0],np.nan),label='Filtro'); ax[0,0].plot(h,np.where(j,z[:,0],np.nan),'--',label='WRF · ORACLE'); ax[0,0].fill_between(h,zh[:,0]-s,zh[:,0]+s,where=j,alpha=.23,label='±1 SD del modelo'); ax[0,0].legend(); ax[0,0].set(xlabel='Horas UTC desde inicio de C0',title='Estado residual, modo 1')
    ax[0,1].plot(h,np.where(j,out[-1][:,0],np.nan)); ax[0,1].set(title='Innovación PC1 de GFS',xlabel='Horas UTC desde inicio de C0')
    ax[0,2].semilogy(np.arange(1,17),inf['singular_values'],'o-'); ax[0,2].set(xlabel='Índice',title='Observabilidad del subespacio residual')
    for i,ch in enumerate((0,2,3)):
        q=st['C'][0].reshape(70,35,4)[...,ch]; m=max(1e-8,abs(q).max()); im=ax[1,i].imshow(q,origin='lower',cmap='RdBu_r',vmin=-m,vmax=m); ax[1,i].set_title('EOF1: '+('RH','T','U','V')[ch]); fig.colorbar(im,ax=ax[1,i])
    fig.savefig(ROOT/'h3.png',dpi=130); p.close(fig); return ('h3.png',)


if __name__=='__main__':
    from .run import one
    one('assimilation')
