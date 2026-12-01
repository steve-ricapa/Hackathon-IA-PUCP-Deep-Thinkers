"""Paired diagnostics; all projections using evaluation labels are descriptive."""
import numpy as np
from scipy.ndimage import gaussian_filter

from train.agent_a.round33.data import S
from train.agent_a.round33.geo import interpolate
from .solar_geometry import solar, intervals

UV = S[2:]


def grids(s):
    from train.agent_a.round16.operators import Grid
    return {k: Grid(s,k) for k in (9,15,27)}


def remap(x,s):
    lo,la = np.meshgrid(s['wrf_lons'],s['wrf_lats'])
    return np.stack([interpolate(s['gfs_lats'],s['gfs_lons'],v,la,lo) for v in x])


def grad(z, la, lo):
    r = 6_371_000
    return np.stack((np.gradient(z,r*np.deg2rad(lo),axis=1)/np.cos(np.deg2rad(la))[:,None],
                     np.gradient(z,r*np.deg2rad(la),axis=0)),-1)


def terrain(s):
    z = s['dem'].astype(float); la,lo=s['wrf_lats'],s['wrf_lons']; g=grad(z,la,lo)
    n=np.linalg.norm(g,axis=-1); slope=g/np.maximum(n[...,None],1e-12)
    rel=z-gaussian_filter(z,3,mode='nearest'); sm=gaussian_filter(z,3,mode='nearest')
    # Least-curvature direction of the smoothed DEM approximates the valley axis.
    d=grad(sm,la,lo); h=(grad(d[...,0],la,lo),grad(d[...,1],la,lo))
    matrix=np.stack(h,-1); _,v=np.linalg.eigh((matrix+matrix.swapaxes(-1,-2))/2)
    vals=np.linalg.eigvalsh((matrix+matrix.swapaxes(-1,-2))/2)
    axis=np.where((np.abs(vals[...,0])<=np.abs(vals[...,1]))[...,None],v[...,0],v[...,1]); axis*=np.where(axis[...,1:]<0,-1,1)
    ij=np.indices(z.shape); inner=(ij[0]>=3)&(ij[0]<z.shape[0]-3)&(ij[1]>=3)&(ij[1]<z.shape[1]-3)
    loz,hiz=np.quantile(z,[1/3,2/3]); vlo,vhi=np.quantile(rel,[.25,.75])
    valley=rel<=vlo; crest=rel>=vhi; steep=n>=np.quantile(n,.75)
    masks=dict(valley=valley,crest=crest,steep=steep,low=z<=loz,high=z>=hiz,interior=inner,border=~inner,
               corridor=valley&(vals[...,1]>2*np.abs(vals[...,0])), east_facing=(slope[...,0]<-.707)&steep,
               west_facing=(slope[...,0]>.707)&steep, north_facing=(slope[...,1]<-.707)&steep,
               south_facing=(slope[...,1]>.707)&steep)
    return g,slope,axis,masks


def cross(v):
    return np.stack((-v[...,1],v[...,0]),-1)


def amplitude_direction(p, y):
    p,y=np.asarray(p,dtype=float),np.asarray(y,dtype=float)
    sp,sy=np.linalg.norm(p,axis=-1),np.linalg.norm(y,axis=-1)
    fast=(sp>.1)&(sy>.1)
    dot=np.sum(p*y,-1); det=p[...,0]*y[...,1]-p[...,1]*y[...,0]
    angle=np.abs(np.rad2deg(np.arctan2(det,dot)))
    amp=(sp-sy)**2; direction=2*np.maximum(0,sp*sy-dot)
    np.testing.assert_allclose(amp+direction,np.sum((p-y)**2,-1),atol=2e-12,rtol=1e-12)
    return sp,sy,fast,angle,amp,direction


def area_sse(r, grid):
    return np.einsum('ij,tijv->v',grid.area,(r/UV)**2)


def temporal(t,r,gr,daily=False):
    n=len(t); h=t.astype('int64')%24; a=h*np.pi/12
    weeks=(t.astype('int64')-np.datetime64('2024-04-07','h').astype('int64'))//168
    w=np.unique(weeks,return_inverse=True)[1]; x=np.ones((n,1)); z=r.reshape(n,-1)
    decomposed={}; last=np.zeros_like(z)
    components=[('bias',np.empty((n,0))),('harmonic24_12',np.column_stack((np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)))),
                ('slow_week',np.eye(w.max()+1)[w][:,1:])]
    if daily:
        day=np.unique(t.astype('datetime64[D]'),return_inverse=True)[1]
        components.append(('daily_offsets_after_week',np.eye(day.max()+1)[day][:,1:]))
    for name,columns in components:
        x=np.column_stack((x,columns)); fit=x@np.linalg.lstsq(x,z,rcond=None)[0]
        decomposed[name]=(fit-last).reshape(r.shape); last=fit
    decomposed['remainder']=(z-last).reshape(r.shape)
    q=sum(float(np.sum((v/UV)**2)) for v in decomposed.values()); np.testing.assert_allclose(q,np.sum((r/UV)**2),rtol=1e-11)
    return {k:dict(fraction=float(np.sum((v/UV)**2)/q),
                   bands={str(km):[area_sse(p,g).tolist() for p in g.parts(v)] for km,g in gr.items()}) for k,v in decomposed.items()}


def stratify(t,b,y,gfs,s,grid):
    lo,la=np.meshgrid(s['wrf_lons'],s['wrf_lats']); _,h,el,_=solar(t,la,lo)
    g, up, axis, regions=terrain(s); r=y-b; coarse=grid.parts(r)[0]
    sp,sy,fast,angle,amp,direction=amplitude_direction(b,y); sg=np.linalg.norm(gfs,axis=-1)
    def info(mask):
        mask=np.broadcast_to(mask,sp.shape); count=int(mask.sum()); m=mask&fast
        if not count: return dict(hours=0,pixels=0)
        return dict(hours=int(mask.any((1,2)).sum()),pixels=count,sse_norm=float(np.sum((r[mask]/UV)**2)),
                    rmse=np.sqrt(np.mean(r[mask]**2,0)).tolist(),uv_bias=np.mean(r[mask],0).tolist(),
                    gfs_speed=float(sg[mask].mean()),wrf_speed=float(sy[mask].mean()),speed_bias=float((sp-sy)[mask].mean()),
                    speed_rmse=float(np.sqrt(amp[mask].mean())),angle_mae=float(angle[m].mean()) if m.any() else None,
                    angle_n=int(m.sum()),amp_sse=float(amp[mask].sum()),dir_sse=float(direction[mask].sum()),
                    amp_noncalm_sse=float(amp[m].sum()),dir_noncalm_sse=float(direction[m].sum()),
                    coarse9_sse=float(np.sum(np.where(mask[...,None],(coarse/UV)**2,0)*grid.area[...,None])),
                    slope_bias=float(np.sum(r*up,-1)[mask].mean()),slope_cross_bias=float(np.sum(r*cross(up),-1)[mask].mean()),
                    slope_ref=float(np.sum(y*up,-1)[mask].mean()),slope_baseline=float(np.sum(b*up,-1)[mask].mean()),
                    corridor_bias=float(np.sum(r*axis,-1)[mask].mean()),corridor_cross_bias=float(np.sum(r*cross(axis),-1)[mask].mean()))
    im=intervals(h,el); assert np.all(sum(im.values())==1)
    return dict(overall=info(True),solar={k:info(v) for k,v in im.items()},
                region={k:info(v) for k,v in regions.items()},
                solar_steep={k:info(v&regions['steep']) for k,v in im.items()},
                solar_corridor={k:info(v&regions['corridor']) for k,v in im.items()},
                utc={str(j):info((t.astype('int64')%24==j)[:,None,None]) for j in np.unique(t.astype('int64')%24)})


def turns(t,b,y,x):
    from .phase import exact_index
    j=exact_index(t,t,3); ok=j>=0; ij=j[ok]
    def turn(v):
        a,c=v[ok],v[ij]; s=np.linalg.norm(a,axis=-1); u=np.linalg.norm(c,axis=-1)
        det=c[...,0]*a[...,1]-c[...,1]*a[...,0]; dot=np.sum(a*c,-1)
        return np.arctan2(det,dot),(s>.3)&(u>.3)
    p,v=turn(b); r,w=turn(y); g,d=turn(x); m=v&w&d
    if not m.any(): return dict(hours=int(ok.sum()),pixels=0)
    change=np.abs(r)>=np.pi/3; pc=np.abs(p)>=np.pi/3; gc=np.abs(g)>=np.pi/3
    sse=np.sum(((y[ok]-b[ok])/UV)**2,-1)
    return dict(hours=int(ok.sum()),pixels=int(m.sum()),large_ref_fraction=float(change[m].mean()),
                large_r28_fraction=float(pc[m].mean()),large_gfs_fraction=float(gc[m].mean()),
                recall_r28=float(pc[change&m].mean()) if np.any(change&m) else None,
                precision_r28=float(change[pc&m].mean()) if np.any(pc&m) else None,
                sse_fraction_large_turn=float(sse[m&change].sum()/sse[m].sum()),
                circular_turn_mae=float(np.mean(np.abs(np.angle(np.exp(1j*(p[m]-r[m])))))*180/np.pi))
