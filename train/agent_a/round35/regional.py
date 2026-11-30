"""Causal feature bank and direct, absolute coarse-vector controls."""
from dataclasses import dataclass
import numpy as np

from train.agent_a.round34.diagnostics import remap, grad
from train.agent_a.round34.solar_geometry import solar
from .events import lookup,reduce,tiles
from .circular import speed,unit,CALM
from .diagnostics import UV


def prepare(t,x,s,g):
    """All transforms here are fixed, not fitted across the archive."""
    field=np.concatenate([g.down(remap(chunk,s)) for chunk in np.array_split(x,len(x)//72+1)]).astype('float32')
    n,ny,nx,_=field.shape; m=tiles((ny,nx)); z=g.down(s['dem'][None,...,None])[0,...,0]
    lon,lat=np.meshgrid(s['wrf_lons'],s['wrf_lats']); xy=g.down(np.stack((lon,lat),-1)[None])[0]; L,A=np.moveaxis(xy,-1,0)
    _,h,el,_=solar(t,A,L); a=h*np.pi/12; phase=np.stack((np.sin(a),np.cos(a),np.sin(2*a),np.cos(2*a)),axis=-1)
    shift=lambda r: np.broadcast_to(r,(n,*r.shape))
    und=grad(s['dem'],s['wrf_lats'],s['wrf_lons']); slope=g.down(und[None])[0]; tt=(z-z.mean())/1500
    geo=shift(np.stack((tt,L-L.mean(),A-A.mean(),slope[...,0],slope[...,1]),-1)); solar_static=phase[..., :2,None]*geo[...,None,:3];
    solar_static=solar_static.reshape(n,ny,nx,6)
    sch=np.exp(-.5*((h-15.5)/1.8)**2)*(el>=0)
    tz=shift(np.eye(12)[m]); times=np.column_stack((np.sin(t.astype(int)%24*np.pi/12),np.cos(t.astype(int)%24*np.pi/12)))
    clock=np.concatenate((phase,sch[...,None]),-1); wind=field[...,2:]; mag=speed(wind)
    vy,vx=g.spacing; dUdy,dUdx=np.gradient(wind[...,0],vy,vx,axis=(1,2)); dVdy,dVdx=np.gradient(wind[...,1],vy,vx,axis=(1,2));
    div=(dUdx+dVdy); curl=(dVdx-dUdy); syn=field.mean((1,2)); syn1=np.broadcast_to(syn[:,None,None,:],field.shape)
    zone=reduce(field,m); zon1=zone[:,m]; off=field-zon1
    flow=np.sum(wind*shift(slope),-1)
    now=np.concatenate((clock,geo,solar_static,tz,field,syn1,off,zone[:,m]-syn1,np.stack((div,curl,mag,flow),-1)),axis=-1,dtype=np.float32)
    lagparts=[]; turns=[]; waves=[]
    for lag in (1,2,3,6,12):
        v,ok=lookup(t,field,lag); d=field-v; u=v[...,2:]; a=unit(u); b=unit(wind);
        valid=(speed(u)>=CALM)&(mag>=CALM)&ok[:,None,None]
        sin=(a[...,0]*b[...,1]-a[...,1]*b[...,0])*valid; cos=(np.sum(a*b,-1)-1)*valid
        lagparts.extend((d,np.broadcast_to(ok[:,None,None,None],(n,ny,nx,1))))
        if lag in (1,2,3,6): turns.append(np.stack((sin,cos,(mag-speed(u))*valid),-1))
        if lag in (1,2,3): waves.append(u)
    lag=np.concatenate(lagparts,axis=-1,dtype=np.float32); hodo=np.concatenate(turns+[
        np.stack((speed(wind-2*waves[0]+waves[1]),speed(waves[0]-2*waves[1]+waves[2])),axis=-1)],axis=-1,dtype=np.float32)
    history=np.concatenate((now,lag),-1); aug=np.concatenate((history,hodo),-1)
    # Absolute field controls see the same inputs as the corresponding experts.
    glob=np.column_stack((times,field[:,::4,::3].reshape(n,-1),zone.reshape(n,-1),reduce(lag,m).reshape(n,-1)))
    return dict(now=now,hodo=aug,mask=m,world=glob,clock=clock,
                tile_now=reduce(now,m),tile_history=reduce(history,m),tile_hodo=reduce(aug,m),
                pm=sch,wind=wind,region_wind=reduce(wind,m),hours=t.astype(int)%24)


@dataclass
class Ridge:
    mean: np.ndarray
    sd: np.ndarray
    w: np.ndarray

    def predict(self,x):
        q=np.clip((x-self.mean)/self.sd,-6,6); return q@self.w[1:]+self.w[0]


def fit_ridge(x,y,lam=.02):
    x=np.asarray(x,dtype=float); mu=x.mean(0); sd=np.maximum(x.std(0),1e-8)
    X=np.column_stack((np.ones(len(x)),np.clip((x-mu)/sd,-6,6)))
    penalty=np.eye(X.shape[1])*(lam*len(x)); penalty[0,0]=0
    w=np.linalg.solve(X.T@X+penalty,X.T@y)
    return Ridge(mu,sd,w)


def climatology(t,y,tr):
    h=t.astype(int)%24; global_mean=y[tr].mean(0)
    return np.stack([y[tr&(h==k)].mean(0) if np.any(tr&(h==k)) else global_mean for k in range(24)])


def direct_field(t,x,y,tr,g,rank=None,export=False):
    """Absolute WRF ridge and RRR8 with matrix metric of P, not grid-cell RMSE."""
    h=t.astype(int)%24; cl=climatology(t,y,tr); X=x[tr]; f=(y[tr]-cl[h[tr]])/UV
    py=np.linalg.qr(g.py,mode='reduced')[1]; px=np.linalg.qr(g.px,mode='reduced')[1]
    z=g.apply(py,px,f).reshape(len(f),-1)
    if rank is None:
        mod=fit_ridge(X,z,.25); q=mod.predict(x)
        if export:
            state=dict(world_cl=cl,world_mean=mod.mean,world_sd=mod.sd,world_w=mod.w,
                       world_py=np.linalg.inv(py),world_px=np.linalg.inv(px))
            return reload_world(t,x,g,state),state
    else:
        if export: raise ValueError('Only direct ridge is serialized')
        mu=X.mean(0); sd=np.maximum(X.std(0),1e-8); xa=np.clip((X-mu)/sd,-6,6)
        u,d,v=np.linalg.svd(xa,full_matrices=False); n=min(64,len(d)); a=u[:,:n].T@(z-z.mean(0));
        inv=d[:n]/(d[:n]**2+.25*len(X)); _,_,vec=np.linalg.svd((a*d[:n,None]*np.sqrt(inv/np.maximum(d[:n],1e-12))[:,None]),full_matrices=False)
        vv=vec[:rank]; beta=(v[:n].T*inv)@(a@vv.T)@vv
        q=np.clip((x-mu)/sd,-6,6)@beta+z.mean(0)
    return cl[h]+g.apply(np.linalg.inv(py),np.linalg.inv(px),q.reshape(len(x),*g.shape,2))*UV


def reload_world(t,x,g,state):
    r=Ridge(state['world_mean'],state['world_sd'],state['world_w']); q=r.predict(x)
    return state['world_cl'][t.astype(int)%24]+g.apply(state['world_py'],state['world_px'],q.reshape(len(x),*g.shape,2))*UV
