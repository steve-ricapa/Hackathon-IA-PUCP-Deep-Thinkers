"""Matched one-hour semilagrangian T/vapor probe over official GFS alignment."""
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import episodes, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .terrain import local_fit


def es(t):
    c=t-273.15
    return 6.112*np.exp(17.67*c/(c+243.5))


def represent(z,vapor):
    z=z.copy()
    if vapor: z[...,0]=z[...,0]*es(z[...,1])/100
    return z


def sample(z, wind, dy, dx):
    j,i=np.indices(z.shape[:2]); u,v=wind[...,0],wind[...,1]
    y=j-v*(3600/dy); x=i-u*(3600/dx)
    return np.stack([map_coordinates(z[...,k],[y,x],order=1,mode='nearest') for k in range(z.shape[-1])],axis=-1)


def main():
    d,m=inputs(); rows={}; cost={}; grid=Grid(d.static,9)
    a=bilinear(d.x,d.static).astype(float); lat=d.static['wrf_lats']; lon=d.static['wrf_lons']
    dy=111195*np.diff(lat).mean(); dx=111195*np.cos(np.deg2rad(lat.mean()))*np.diff(lon).mean()
    for cut in CUTS:
        tick=perf_counter(); tr,va,_,h,t0=setup(d,cut); ids=np.r_[tr,va]; n=len(tr)
        j=np.searchsorted(h,h[ids]-1).clip(0,len(h)-1); j=np.where(h[j]==h[ids]-1,j,ids)
        now=a[ids]; old=a[j]; ref=reference(d,cut,m); y=d.y[va]; base=evaluate(ref,y)
        assert np.all((210<now[...,1])&(now[...,1]<340)), 'T debe estar en Kelvin'
        rows[cut]={'r28':dict(sse=base.tolist())}
        for name,shift,vapor in [('rh-anchor',False,False),('rh-shift',True,False),('vap-anchor',False,True),('vap-shift',True,True)]:
            present=represent(now[...,:2],vapor); lag=represent(old[...,:2],vapor)
            if shift: lag=np.stack([sample(z,v[...,2:],dy,dx) for z,v in zip(lag,now)])
            u=.5*(present+lag); c=h[ids]%24
            yc=represent(d.y[tr,...,:2],vapor)
            mu=np.stack([u[:n][c[:n]==k].mean(0) for k in range(24)])
            cy=np.stack([yc[c[:n]==k].mean(0) for k in range(24)])
            feature=(u-mu[c]).reshape(len(ids),-1,2); tar=(yc-cy[c[:n]]).reshape(n,-1,2)
            z=local_fit(feature[:n],tar,feature[n:],[0,1]).reshape(len(va),*now.shape[1:3],2)+cy[c[n:]]
            if vapor: z[...,0]=100*z[...,0]/es(z[...,1])
            p=ref.copy(); p[...,:2]+=.25*(z-ref[...,:2]); p[...,0]=p[...,0].clip(0,100)
            ss=evaluate(p,y); cc,ff=grid.parts((p[...,:2]-y[...,:2])/S[:2]);
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(cc).sum()),fine=float(np.square(ff).sum()),
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
        cost[cut]=perf_counter()-tick
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'transport.json',dict(rows=rows,panel=p,seconds=cost))
    print({n:round(v['score'],6) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
