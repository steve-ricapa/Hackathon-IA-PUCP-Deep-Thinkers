"""Reduced terrain operators and a geometric shadow test (no irradiance data)."""
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, regress, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .seasonal import solar_angles


def laplacian(dem, terrain=True, direction=0.):
    ny,nx=dem.shape; ids=np.arange(dem.size).reshape(dem.shape)
    mat=np.zeros((dem.size,dem.size))
    for a,b,dx,dy in [(ids[:,:-1],ids[:,1:],1,0),(ids[:-1],ids[1:],0,1),
                      (ids[:-1,:-1],ids[1:,1:],1,1),(ids[:-1,1:],ids[1:,:-1],-1,1)]:
        a,b=a.ravel(),b.ravel(); r2=dx*dx+dy*dy
        w=(1+2*(dx*np.cos(direction)+dy*np.sin(direction))**2/r2)/r2
        if terrain: w=w*np.exp(-np.abs(dem.flat[a]-dem.flat[b])/500)
        mat[a,b]=-w; mat[b,a]=-w
    return mat-np.diag(mat.sum(1))


def horizons(dem, dy, dx, count=16, radius=12):
    j,i=np.indices(dem.shape); out=[]
    for a in np.arange(count)*2*np.pi/count:
        values=[]
        for r in range(1,radius+1):
            jj=j+r*np.cos(a); ii=i+r*np.sin(a)
            z=map_coordinates(dem.astype(float),[jj,ii],order=1,mode='nearest')
            valid=(jj>=0)&(jj<=dem.shape[0]-1)&(ii>=0)&(ii<=dem.shape[1]-1)
            values.append(np.where(valid,(z-dem)/np.hypot(r*dy*np.cos(a),r*dx*np.sin(a)),0))
        out.append(np.arctan(np.maximum(0,np.max(values,axis=0))))
    return np.stack(out)


def local_fit(x,y,q,features):
    # Pixelwise contracted projection, fit on official prefix only (rows, pixels, features).
    x,q=x[...,features],q[...,features]; mu=x.mean(0); sd=x.std(0).clip(.03)
    x,q=(x-mu)/sd,(q-mu)/sd
    ymean=y.mean(0); rhs=np.einsum('tpf,tpv->pfv',x,y-ymean,optimize=True)
    cov=np.einsum('tpf,tpg->pfg',x,x,optimize=True)
    cov+=np.eye(cov.shape[-1])*len(x)*.20
    return np.einsum('tpf,pfv->tpv',q,np.linalg.solve(cov,rhs))+ymean


def main():
    d,m=inputs(); rows={}; timing={}; grid=Grid(d.static,9); rng=32
    dem=d.static['dem']; lat=d.static['wrf_lats']; lon=d.static['wrf_lons']
    hor=horizons(dem,111195*np.diff(lat).mean(),111195*np.cos(np.deg2rad(lat.mean()))*np.diff(lon).mean())
    cd=grid.down(dem[None,...,None])[0,...,0]
    mats={(t,a):eigh(laplacian(cd,t,a*np.pi/4)) for t in (False,True) for a in range(4)}
    bases={name:eigh(sum(laplacian(cd,t,a*np.pi/4) for a in (0,2))/2,subset_by_index=(0,15))[1]
           for name,t in [('uniform-16',False),('terrain-16',True)]}
    for k in CUTS:
        tick=perf_counter(); tr,va,_,h,t0=setup(d,k); z,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=z.mean(0),z.std(0).clip(.03)
        pca=PCA(n_components=32,random_state=rng,svd_solver='randomized').fit((z-mu)/sd)
        z,q=pca.transform((z-mu)/sd),pca.transform((q-mu)/sd)
        yy=Grid.apply(np.linalg.inv(qy.T@grid.py),np.linalg.inv(qx.T@grid.px),y.reshape(len(y),*grid.shape,2)).reshape(len(y),-1,2)
        ref=reference(d,k,m); truth=d.y[va]; predictions={}
        for n,base in bases.items():
            w=np.einsum('pr,tpv->trv',base,yy)
            p=regress('ridge',z,w.reshape(len(z),-1),q).reshape(len(q),16,2)
            uv=grid.up(np.einsum('pr,trv->tpv',base,p).reshape(len(q),*grid.shape,2))*S[2:]+off[...,2:]
            predictions[n]=ref.copy(); predictions[n][...,2:] += .25*grid.parts(uv-ref[...,2:])[0]
        # Elliptic response to aligned, area-averaged GFS. Same pointwise gain
        # and intercept for raw/flat/terrain; weights vary only with causal wind axis.
        ids=np.r_[tr,va]; raw=bilinear(d.x[ids],d.static).astype(float)/S
        source=np.copy(raw); coarse=grid.down(raw).reshape(len(ids),-1,4)
        uv=coarse[...,2:].mean(1); axis=np.round(np.arctan2(uv[:,1],uv[:,0])*4/np.pi).astype(int)%4
        for n,fit in [('raw-anchor',None),('uniform-elliptic',False),('terrain-elliptic',True)]:
            smooth=coarse.copy()
            if fit is not None:
                for a in range(4):
                    eig,v=mats[fit,a]; ix=axis==a
                    smooth[ix]=v@((v.T@coarse[ix])/(1+.25*eig[None,:,None]))
            anchor=grid.up(smooth.reshape(len(ids),*grid.shape,4))
            # One fitted local response per channel; avoid multi-channel coupling in this arm.
            means=np.stack([anchor[:len(tr)][h[tr]%24==i].mean(0) for i in range(24)])
            ax=anchor-means[h[ids]%24]; yt=d.y[tr]/S
            cy=np.stack([yt[h[tr]%24==i].mean(0) for i in range(24)])
            yy=yt-cy[h[tr]%24]; u=ax[:len(tr)]
            gain=(u*yy).mean(0)/((u*u).mean(0)+.02)
            p=(cy[h[va]%24]+ax[len(tr):]*gain)*S
            predictions[n]=ref+.25*(p-ref)
        elevation, azimuth=solar_angles(h[ids],lat.mean(),lon.mean())
        bin_id=np.round(azimuth*len(hor)/(2*np.pi)).astype(int)%len(hor)
        sunlit=np.maximum(0,np.sin(elevation))[:,None,None]*np.ones_like(dem)
        shadow=sunlit*(elevation[:,None,None]>hor[bin_id])
        geom=np.stack([source[...,0],source[...,1],sunlit,shadow],axis=-1).reshape(len(ids),dem.size,4)
        yy=(d.y[tr,...,:2]/S[:2]).reshape(len(tr),dem.size,2)
        # Compare the same feature count (clear solar vs terrain-occluded solar).
        for n,feat in [('solar-clear',[0,1,2]),('solar-shadow',[0,1,3])]:
            p=local_fit(geom[:len(tr)],yy,geom[len(tr):],feat).reshape(len(va),*dem.shape,2)*S[:2]
            pred=ref.copy(); pred[...,:2]+=.25*(p-ref[...,:2]); predictions[n]=pred
        ref_sse=evaluate(ref,truth); rows[k]={'r28':{'sse':ref_sse.tolist()}}
        for n,p in predictions.items():
            ss=evaluate(p,truth); c,f=grid.parts((p-truth)/S)
            rows[k][n]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                            episodes={w:episodes(ss,ref_sse,h[va],t0,w) for w in (24,72,168)})
        timing[k]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'terrain.json',dict(rows=rows,panel=panel,seconds=timing))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
