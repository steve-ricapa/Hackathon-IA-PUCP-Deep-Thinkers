"""Directional upstream height and valley geometry from the official DEM only."""
import numpy as np

from train.agent_a.round14.physics import terrain
from train.agent_a.round14.views import sun
from train.shared.geo import bilinear
from .baseline import steps
from .geometry import axes,mesh,sample


def barrier(dem,x,y,uv,distances=(3.,9.,15.,21.,27.)):
    xy=mesh(x,y); speed=np.linalg.norm(uv,axis=-1); unit=uv/np.maximum(speed[...,None],.5)
    height=np.zeros(speed.shape); crest=np.zeros_like(height)
    for r in distances:
        pos=xy-r*unit; ok=((pos[...,0]>=x[0])&(pos[...,0]<=x[-1])&(pos[...,1]>=y[0])&(pos[...,1]<=y[-1])&(speed>=.5))
        dz=sample(dem[...,None],x,y,pos)[...,0]-dem; top=ok&(dz>height)
        height=np.where(top,dz,height); crest=np.where(top,r,crest)
    return height,crest


def thermal_state(forcing,hours,tau):
    if tau<=0: raise ValueError('tau must be positive')
    f=np.asarray(forcing); z=np.empty_like(f,dtype='float64'); p=np.zeros_like(f[0],dtype='float64')
    for i,dt in enumerate(steps(hours)):
        # No invented forcing during gaps. Zero equilibrium until the new hour.
        p=np.exp(-dt/tau)*p+(-np.expm1(-1/tau))*f[i]; z[i]=p
    return z


def inputs(gfs,times,static,mode='physics'):
    h=times.hour.to_numpy()*np.pi/12; t=terrain(static); dem=t['z']; x,y=axes(static); uv=bilinear(gfs,static)[...,2:].astype('float64'); speed=np.linalg.norm(uv,axis=-1)
    H,crest=barrier(dem,x,y,-uv if mode=='reverse' else uv)
    if mode=='isotropic': H=np.broadcast_to(np.mean([barrier(dem,x,y,np.broadcast_to(v,dem.shape+(2,)))[0] for v in [(1.,0.),(-1.,0.),(0.,1.),(0.,-1.)]],axis=0),H.shape)
    a=np.stack((t['c'],t['s']),-1)
    if mode=='rotate': a=a[...,[1,0]]*[-1,1]
    n=a[...,[1,0]]*[-1,1]; downslope=np.stack((t['gx'],t['gy']),-1); gradient=np.linalg.norm(downslope,axis=-1)
    lat,lon=np.meshgrid(static['wrf_lats'],static['wrf_lons'],indexing='ij'); e,no,z,*_=sun(times,lat.ravel(),lon.ravel()); e,no,z=[f.reshape(speed.shape) for f in (e,no,z)]
    incidence=(z-e*t['gx']-no*t['gy'])/np.sqrt(1+gradient**2)
    forcing=(np.where(z>0,np.maximum(incidence,0),-.25)/(1+speed/4))
    if mode=='flat': H=np.zeros_like(H); ups=np.zeros_like(downslope); cf=np.zeros_like(gradient)
    else: ups=downslope/gradient[...,None].clip(.02); cf=t['confidence']
    return dict(height=H,crest=crest,speed=speed,conf=np.broadcast_to(cf,speed.shape),
                normal=(uv*n).sum(-1),normal_axis=n,up=ups,forcing=forcing,hour=np.column_stack((np.sin(h),np.cos(h))),
                basin=(-t['tpi']).clip(0),axis=a,gx=t['gx'],gy=t['gy'])
