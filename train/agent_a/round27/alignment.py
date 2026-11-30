"""H1: explicit backward warp in km; offline targets and forward prediction are separate."""
from time import perf_counter

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from train.agent_a.round16.operators import Grid
from .baseline import CUTS, DEV, ROOT, S, score_mask, steps
from .evaluate import SEED, prior_keys, report_file, result, ridge, save_model
from .geometry import axes,mesh,sample


def modes(x,y,kind):
    p=mesh(np.linspace(-1,1,len(x)),np.linspace(-1,1,len(y))); u,v=np.moveaxis(p,-1,0); one=np.ones_like(u)
    if kind=='translation': return one[...,None]
    if kind=='affine': return np.stack((one,u,v),-1)
    if kind=='modal': return np.stack((one,np.sin(np.pi*u/2),np.sin(np.pi*v/2),np.cos(np.pi*u),np.cos(np.pi*v),u*v),-1)
    ny,nx=map(int,kind.split('x'))
    def basis(n,z): return make_interp_spline(np.linspace(-1,1,n),np.eye(n),k=min(n-1,3))(z)
    a=np.einsum('ik,jl->ijkl',basis(ny,v[:,0]),basis(nx,u[0])).reshape(len(y),len(x),-1)
    # Common translation plus low-frequency control-point departures.
    return np.concatenate((one[...,None],a[...,:-1]-a[...,-1:]),-1)


class Warp:
    def __init__(self,x,y,kind='translation'):
        self.x=x; self.y=y; self.pos=mesh(x,y); self.m=modes(x,y,kind); self.k=self.m.shape[-1]
        self.mx=np.gradient(self.m,x,axis=1); self.my=np.gradient(self.m,y,axis=0)
        self.mm=self.m.reshape(-1,self.k); self.gx=self.mx.reshape(-1,self.k); self.gy=self.my.reshape(-1,self.k)
        self.K=(2e-4*self.mm.T@self.mm+.05*(self.gx.T@self.gx+self.gy.T@self.gy))/len(self.mm)
        self.bounds=[(-15.,15.)]*2+[(-4.,4.)]*(2*self.k-2)

    def jac(self,c):
        dx=self.mx@c; dy=self.my@c
        return (1+dx[...,0])*(1+dy[...,1])-dx[...,1]*dy[...,0]

    def apply(self,f,c): return sample(f,self.x,self.y,self.pos+self.m@c)

    def fit(self,f,a,y,scale,starts=None,previous=None):
        """f and a are time×H×W×C; a stays attached to the target grid."""
        def obj(z):
            c=z.reshape(self.k,2); pos=self.pos+self.m@c; g=np.zeros((self.k,2)); loss=0.
            for frame,anchor,target in zip(f,a,y):
                value,j=sample(frame,self.x,self.y,pos,True); e=(value+anchor-target)/scale
                loss+=np.square(e).mean(); g+=self.mm.T@(2*np.sum((e/scale)[...,None]*j,axis=-2).reshape(-1,2)/e.size)
            l=loss/len(f)+np.sum(c*(self.K@c)); g=g/len(f)+2*self.K@c
            if previous is not None:
                p,dt=previous; d=c-p; l+=.001*np.sum(d*d)/dt; g+=.002*d/dt
            if self.k>1:
                dx=self.mx@c; dy=self.my@c; j=(1+dx[...,0])*(1+dy[...,1])-dx[...,1]*dy[...,0]
                bad=np.minimum(j-.5,0).ravel(); l+=30*np.mean(bad**2); bad*=60/len(bad)
                g[:,0]+=self.gx.T@(bad*(1+dy[...,1]).ravel())-self.gy.T@(bad*dx[...,1].ravel())
                g[:,1]+=self.gy.T@(bad*(1+dx[...,0]).ravel())-self.gx.T@(bad*dy[...,0].ravel())
            return l,g.ravel()
        starts=[np.zeros(2*self.k)] if starts is None else starts
        # Do not rely on a derivative at interpolation knots or a zero-only basin.
        seed=min(starts,key=lambda c:obj(c)[0]); opt=minimize(obj,seed,method='L-BFGS-B',jac=True,bounds=self.bounds,options={'maxiter':22,'ftol':1e-9})
        candidates=[np.zeros(2*self.k),seed,opt.x]; c=min(candidates,key=lambda z:obj(z)[0]).reshape(self.k,2)
        if self.jac(c).min()<=.35:
            for w in (.75,.5,.25,0.):
                if self.jac(w*c).min()>.35 and obj((w*c).ravel())[0]<=obj(np.zeros(2*self.k))[0]: c=w*c; break
        return c


def climate(train):
    p=np.concatenate([z.base[...,2:] for z in train]); h=np.concatenate([z.times.hour for z in train]); return np.stack([p[h==i].mean(0) for i in range(24)])


def features(gfs,hours):
    v=gfs[:,2::4,2::3].reshape(len(gfs),-1).astype('float64'); dt=steps(hours)
    previous=np.r_[v[:1],v[:-1]]; change=(v-previous)*(dt[:,None]==1); angle=hours%24*np.pi/12
    return np.column_stack((v,change,np.sin(angle),np.cos(angle)))


def predict(state,gfs,hours,base,warp):
    a=state['clim'][hours%24]; src=base[...,2:]-a
    d=np.column_stack((np.ones(len(gfs)),(features(gfs,hours)-state['mu'])/state['sd']))@state['beta']; d=d.clip(-15,15)
    q=base.copy()
    for j in range(len(q)): q[j,...,2:]=a[j]+warp.apply(src[j],d[j,None,:])
    return q,d


def apply_series(base,warp,src,anchor,c,ix):
    q=base.copy()
    for i,a,f,d in zip(ix,anchor,src,c): q[i,...,2:]=a+warp.apply(f,d)
    return q


def fit_series(w,src,anchor,y,seed=None,groups=None,hours=None):
    c=np.empty((len(src),w.k,2)); prev=None; grid=[(i,j) for i in (-12,-6,0,6,12) for j in (-12,-6,0,6,12)]
    for ix in (groups if groups is not None else map(lambda i:[i],range(len(src)))):
        i=ix[0]
        starts=[np.r_[s,np.zeros(2*w.k-2)] for s in grid] if seed is None else [np.zeros(2*w.k),np.r_[seed[i].ravel(),np.zeros(2*w.k-2)]]
        lag=None if prev is None or hours is None or hours[i]-hours[prev]>3 else (c[prev],int(hours[i]-hours[prev]))
        c[ix]=w.fit(src[ix],anchor[ix],y[ix],S[2:],starts,lag); prev=ix[-1]
    return c


def amplitude(p,y):
    a=p.mean((1,2),keepdims=True); b=y.mean((1,2),keepdims=True)
    beta=(np.sum((p-a)*(y-b),(1,2),keepdims=True)/np.sum((p-a)**2,(1,2),keepdims=True).clip(1e-10)).clip(.25,2)
    return b+beta*(p-a)


PRIMARY='anomaly-ridge'


def run(bank,audit=False):
    start=perf_counter(); x,y=axes(bank['C0'].static); warp=Warp(x,y); grid=Grid(bank['C0'].static,15); oracles={}; pred={}; offsets={}; details={}; fits={}; models={}; rng=np.random.default_rng(SEED); example=None
    def put(dst,name,k,p): dst.setdefault(name,{})[k]=p
    for k,b in bank.items():
        keys=prior_keys(k); m=score_mask(b.times); ix=np.flatnonzero(m); base=b.base[...,2:]; truth=b.y[m,...,2:]; source=base[m]
        # Climatology for P0 from its causal forecast mean by hour (no WRF), used only for its training target.
        cl=climate([bank[j] for j in keys] if keys else [b]); anchor=cl[b.hours%24]; anom=base-anchor
        fits[k]=fit_series(warp,anom[m],anchor[m],truth)
        if keys:
            X=np.concatenate([features(bank[j].gfs,bank[j].hours)[score_mask(bank[j].times)] for j in keys]); Y=np.concatenate([fits[j][:,0] for j in keys]); mu=X.mean(0); sd=X.std(0).clip(.1)
            xx=np.column_stack((np.ones(len(X)),(X-mu)/sd)); state=dict(mu=mu,sd=sd,beta=ridge(xx,Y,2*len(X)),clim=cl)
            state,meta=save_model(ROOT/'h1'/f'{k}.npz',state,audit); models[k]=dict(**meta,train={j:[str(bank[j].times[0]),str(bank[j].times[-1])] for j in keys})
            q,d=predict(state,b.gfs,b.hours,b.base,warp); alt=b.gfs.copy(); alt[17:]+=1000
            np.testing.assert_allclose(predict(state,alt,b.hours,b.base,warp)[0][:17],q[:17],atol=1e-10)
            put(pred,PRIMARY,k,q); offsets[k]=dict(r2=(1-np.square(d[m]-fits[k][:,0]).sum(0)/np.square(fits[k][:,0]-fits[k][:,0].mean(0)).sum(0).clip(1e-15)).tolist(),
                magnitude_mae=float(np.abs(np.linalg.norm(d[m],axis=-1)-np.linalg.norm(fits[k][:,0],axis=-1)).mean()),
                angular_cosine=float(np.mean(np.sum(d[m]*fits[k][:,0],axis=-1)/(np.linalg.norm(d[m],axis=-1)*np.linalg.norm(fits[k][:,0],axis=-1)).clip(1e-12))))
            # Same ridge targets mapped to a fixed additive template instead of deforming the current field.
            dyn=np.mean([z.base[...,2:].mean(0) for z in (bank[j] for j in keys)],0); template=np.stack((np.gradient(dyn,x,axis=1),np.gradient(dyn,y,axis=0)),-1)
            p=b.base.copy(); p[...,2:]+=np.einsum('ijcp,tp->tijc',template,d); put(pred,'fixed-additive',k,p)
        if k not in DEV: continue
        coarse=grid.up_smooth(grid.down(base)); parts={'full':(source,np.zeros_like(source)), 'anomaly':(anom[m],anchor[m]),'coarse15':(coarse[m],(base-coarse)[m])}
        put(oracles,'identity',k,b.base); c0=None; extra={}
        for mode,(src,a) in parts.items():
            c=fits[k] if mode=='anomaly' else fit_series(warp,src,a,truth); c0=c if mode=='full' else c0
            for form in (('translation','affine','2x3','3x4','modal') if mode=='full' else ('translation','2x3')):
                w=warp if form=='translation' else Warp(x,y,form); v=c if form=='translation' else fit_series(w,src,a,truth,c)
                name=mode+'/'+form; pp=apply_series(b.base,w,src,a,v,ix); put(oracles,name,k,pp)
                mag=np.concatenate([np.linalg.norm(w.m@z,axis=-1).ravel() for z in v]); mindet=min(w.jac(z).min() for z in v)
                extra[name]=dict(params=2*w.k,km_quantiles=np.quantile(mag,[.5,.9,.95,.99]).tolist(),jac_min=float(mindet),
                   direction_mean_east_north=np.mean([np.mean(w.m@z,axis=(0,1)) for z in v],0).tolist(),
                   border_sse_reduction=(np.square(source-truth)-np.square(pp[m,...,2:]-truth))[:,np.pad(np.ones((len(y)-10,len(x)-10),bool),5,constant_values=False)==0].sum((0,1)).tolist())
                if example is None and name=='full/2x3': example=(source[0],pp[ix[0],...,2:],truth[0],w.m@v[0],mag)
        direction=rng.uniform(0,2*np.pi,len(c0)); random=np.linalg.norm(c0,axis=-1)[...,None]*np.column_stack((np.cos(direction),np.sin(direction)))[:,None,:]
        for name,c in [('opposite',-c0),('random-same-norm',random)]: put(oracles,name,k,apply_series(b.base,warp,source,np.zeros_like(source),c,ix))
        for name,f in [('amplitude',amplitude(source,truth)),('warp+amplitude',amplitude(oracles['full/translation'][k][m,...,2:],truth))]:
            p=b.base.copy(); p[ix,...,2:]=f; put(oracles,name,k,p)
        for name,f in [('smooth-only',gaussian_filter(base,(0,1,1,0),mode='nearest')),('past-1h',np.where((steps(b.hours)==1)[:,None,None,None],np.r_[base[:1],base[:-1]],base))]:
            p=b.base.copy(); p[...,2:]=f; put(pred,name,k,p)
        cc=[]
        for ch in range(2): cc.append(fit_series(warp,source[...,ch:ch+1],np.zeros_like(source[...,ch:ch+1]),truth[...,ch:ch+1],c0))
        p=b.base.copy()
        for ch in range(2):
            for i,z in zip(ix,cc[ch]): p[i,...,2+ch]=warp.apply(base[i,...,ch:ch+1],z)[...,0]
        put(oracles,'independent-uv',k,p)
        h=b.hours; g=np.split(np.arange(len(h)),np.flatnonzero((np.diff(h)!=1)|(np.diff(h//3)!=0))+1)
        g=[j for j in g if m[j].any()]; p=b.base.copy()
        for j in g:
            a=j[m[j]][0]; z=c0[np.searchsorted(ix,a)]; c=warp.fit(base[j],np.zeros_like(base[j]),b.y[j,...,2:],S[2:],[np.zeros(2),z.ravel()]); p[a,...,2:]=warp.apply(base[a],c)
        put(oracles,'shared-3h',k,p)
        c=fit_series(warp,source,np.zeros_like(source),truth,c0,hours=b.hours[ix]); put(oracles,'temporal-smooth',k,apply_series(b.base,warp,source,np.zeros_like(source),c,ix)); details[k]=extra
        print('H1 finished',k,flush=True)
    figures=() if audit else plot(example,x,y)
    payload=dict(oracles={n:result(bank,p,'ORACLE') for n,p in oracles.items()},causal={n:result(bank,{k:p[k] for k in DEV},'CAUSAL') for n,p in pred.items()},
                 early={n:result(bank,{k:p[k] for k in ('E0','E1')},'CAUSAL') for n,p in pred.items() if 'E0' in p},displacement=details,skill=offsets,models=models)
    report_file('alignment',payload,audit,perf_counter()-start,figures=figures)
    return payload,pred[PRIMARY]


def plot(example,x,y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    f,g,t,d,mag=example; fig,ax=p.subplots(2,3,figsize=(11,8),layout='constrained'); lim=max(abs(v[...,0]).max() for v in (f,g,t)); e=max(abs(v[...,0]-t[...,0]).max() for v in (f,g)); extent=[x.min(),x.max(),y.min(),y.max()]
    for i,(z,n) in enumerate(zip((f,g,t,f-t,g-t),('Base U','Deformado U · ORACLE','WRF U','Error base U','Error deformado U'))):
        im=ax.flat[i].imshow(z[...,0],origin='lower',extent=extent,cmap='RdBu_r',vmin=-(lim if i<3 else e),vmax=lim if i<3 else e); ax.flat[i].set_title(n); fig.colorbar(im,ax=ax.flat[i],label='m/s'); ax.flat[i].set_xlabel('Este (km)'); ax.flat[i].set_ylabel('Norte (km)')
    xx,yy=np.meshgrid(x,y); ax[0,1].quiver(xx[::5,::5],yy[::5,::5],*np.moveaxis(d[::5,::5],-1,0),angles='xy',scale_units='xy',scale=1,color='black')
    ax[1,2].hist(mag,bins=25); ax[1,2].set(xlabel='|d| (km)',ylabel='Celdas-hora',title='C0 · distribución espacial y temporal'); fig.savefig(ROOT/'h1.png',dpi=130); p.close(fig); return ('h1.png',)


if __name__=='__main__':
    from .run import one
    one('alignment')
