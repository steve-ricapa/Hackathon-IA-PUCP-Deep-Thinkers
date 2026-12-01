"""Rectilinear official grids and explicit true/grid vector transformations."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from pyproj import Proj, Transformer, network
from rasterio.transform import from_origin

network.set_network_enabled(False)


def speed_dir(uv):
    u,v=np.moveaxis(np.asarray(uv),-1,0)
    s=np.hypot(u,v)
    return s,np.where(s==0,0,np.degrees(np.arctan2(-u,-v))%360)


def components(speed,direction):
    t=np.deg2rad(direction)
    return np.stack((-speed*np.sin(t),-speed*np.cos(t)),-1)


def rotate(uv, gamma):
    """True east/north to grid east/north with PROJ convergence in degrees."""
    a=np.deg2rad(gamma); c,s=np.cos(a),np.sin(a); u,v=np.moveaxis(uv,-1,0)
    return np.stack((c*u-s*v,s*u+c*v),-1)


def interpolate(y,x,values,qy,qx,clamp=False):
    if clamp:
        qy=np.clip(qy,min(y),max(y)); qx=np.clip(qx,min(x),max(x))
    return RegularGridInterpolator((y,x),values,bounds_error=True)(np.stack((qy,qx),-1))


def axes(s):
    for k,n,sign in [('gfs_lats',17,-1),('gfs_lons',13,1),('wrf_lats',70,1),('wrf_lons',35,1)]:
        a=s[k]
        if a.shape!=(n,) or not np.isfinite(a).all() or not (sign*np.diff(a)>0).all():
            raise ValueError(f'Unexpected official axis {k}')
    if s['dem'].shape!=(70,35) or not np.isfinite(s['dem']).all():
        raise ValueError('Invalid DEM')


@dataclass(frozen=True)
class Mesh:
    epsg:int
    x0:float
    y1:float
    step:float
    shape:tuple

    @property
    def transform(self): return from_origin(self.x0,self.y1,self.step,self.step)

    def xy(self):
        ny,nx=self.shape
        return np.meshgrid(self.x0+(np.arange(nx)+.5)*self.step,self.y1-(np.arange(ny)+.5)*self.step)

    def ll(self):
        return Transformer.from_crs(self.epsg,4326,always_xy=True).transform(*self.xy())

    def project(self,lon,lat):
        return Transformer.from_crs(4326,self.epsg,always_xy=True).transform(lon,lat)

    def gamma(self,lon,lat): return Proj(f'EPSG:{self.epsg}').get_factors(lon,lat).meridian_convergence

    def halo(self):
        return Mesh(self.epsg,self.x0-self.step,self.y1+self.step,self.step,tuple(i+2 for i in self.shape))

    def gfs(self,uv,s):
        lon,lat=self.ll()
        field=interpolate(s['gfs_lats'],s['gfs_lons'],uv,lat,lon)
        return rotate(field,self.gamma(lon,lat))

    def wrf(self,uv,s):
        lon,lat=np.meshgrid(s['wrf_lons'],s['wrf_lats'])
        x,y=self.project(lon,lat); a,b=self.xy()
        # Edge replication is allowed for the outer half-cell only.
        if (x<a.min()-self.step*.51).any() or (x>a.max()+self.step*.51).any() or (y<b.min()-self.step*.51).any() or (y>b.max()+self.step*.51).any():
            raise ValueError('WRF center outside output pixel footprint')
        return rotate(interpolate(b[:,0],a[0],uv,y,x,clamp=True),-self.gamma(lon,lat))


def official_mesh(s,step=3000,pad=0):
    axes(s); a,b=s['wrf_lats'],s['wrf_lons']
    epsg=(32600 if a.mean()>=0 else 32700)+int((b.mean()+180)//6)+1
    # Include true raster edges; a rectangular metric solver domain needs a small
    # exterior numerical extension at the projected corners, never new terrain.
    ext=lambda x: (x[0]-(x[1]-x[0])/2,x[-1]+(x[-1]-x[-2])/2)
    la,lo=ext(a),ext(b); z=np.linspace(0,1,101)
    lon=np.r_[np.full(len(z),lo[0]),np.full(len(z),lo[1]),lo[0]+z*np.diff(lo)[0],lo[0]+z*np.diff(lo)[0]]
    lat=np.r_[la[0]+z*np.diff(la)[0],la[0]+z*np.diff(la)[0],np.full(len(z),la[0]),np.full(len(z),la[1])]
    x,y=Transformer.from_crs(4326,epsg,always_xy=True).transform(lon,lat)
    x0=np.floor(x.min()/step)*step-pad*step; y1=np.ceil(y.max()/step)*step+pad*step
    nx=int(np.ceil((x.max()-x0)/step))+pad; ny=int(np.ceil((y1-y.min())/step))+pad
    m=Mesh(epsg,x0,y1,step,(ny,nx)); lon,lat=m.ll()
    dem=interpolate(a,b,s['dem'],lat,lon,clamp=True)
    exterior=(lon<lo[0])|(lon>lo[1])|(lat<la[0])|(lat>la[1])
    return m,dem,exterior
