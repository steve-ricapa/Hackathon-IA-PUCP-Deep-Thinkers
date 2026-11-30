"""Paired wind and residual diagnostics; E1 hybrid fit on purged E0 OOF."""
import csv

import numpy as np

from train.agent_a.round16.operators import Grid
from .data import load, cache, S
from .geo import Mesh, interpolate, speed_dir
from .hybrid import apply, fit, fit_features
from .run import json_save, provenance, sample
from .wind_library import response,predict
from .windninja_cli import ROOT,EXE_SHA


def metric(ss):
    rmse=np.sqrt(ss.mean(0)/2450.)
    return dict(hours=len(ss),score=float(1-(rmse/S).mean()),rmse=rmse.tolist())


def sse(a,b): return np.square(a.astype(float)-b).sum((1,2))


def signal(d,r):
    a=(d/S[2:]).reshape(-1,2); b=(r/S[2:]).reshape(-1,2)
    p=(a*b).sum(0); v=np.square(a).sum(0)
    return dict(covariance=((a-a.mean(0))*(b-b.mean(0))).mean(0).tolist(),
                correlation=[float(np.corrcoef(a[:,j],b[:,j])[0,1]) if a[:,j].std()>0 else None for j in range(2)],
                dot=p.tolist(),alpha_oracle=(p/np.maximum(v,1e-20)).tolist(),
                fraction_sse_oracle=float((np.square(p)/np.maximum(v,1e-20)).sum()/np.square(b).sum()))


def evaluate():
    import json
    t,x,y,s=load(labels=True); lon,lat=np.meshgrid(s['wrf_lons'],s['wrf_lats'])
    gfs=lambda z: interpolate(s['gfs_lats'],s['gfs_lons'],z,lat,lon,clamp=True)
    g=gfs(np.moveaxis(x[...,2:],0,2)).transpose(2,0,1,3)
    try:
        from train.shared.geo import bilinear
    except ModuleNotFoundError:
        pass # Only the external comparison path requires historical caches.
    else:
        q=sample(t,x); sd={k:np.asarray(v,dtype=float) if k.endswith(('lats','lons')) else v for k,v in s.items()}
        np.testing.assert_allclose(g[q],bilinear(x[q].astype(float),sd)[...,2:],atol=1e-12)
    hours=t.astype(int); h=hours%24; ids=[]; base=[]; r14=[]; clim=[]
    for k in range(2):
        j,b,r=cache(t,k); mask=hours[j]%3==0; ids.extend(j[mask]); base.extend(b[mask]); r14.extend(r[mask]);
        tr=hours<hours[j[0]]-24
        offsets=np.stack([(y[tr&(h==i),...,2:]-g[tr&(h==i)]).mean(0) for i in range(24)])
        clim.extend(g[j[mask]]+offsets[h[j[mask]]])
    ids=np.array(ids); base=np.array(base); h=hours[ids]; g=g[ids]; yy=y[ids]; b=base[...,2:]; r=yy[...,2:]-b
    assert len(ids)==191
    start=np.datetime64('2024-04-07','h').astype(int); e1=np.datetime64('2024-04-21','h').astype(int)
    train=h<e1-24; test=h>=e1; week=(h-start)//168; grids={k:Grid(s,k) for k in (9,15,27)}
    reg=np.digitize(s['dem'],np.quantile(s['dem'],[1/3,2/3])); interior=np.zeros(reg.shape,bool); interior[3:-3,3:-3]=True
    speed0=np.linalg.norm(g,axis=-1).mean((1,2)); speed_group=np.digitize(speed0,np.quantile(speed0[train],[1/3,2/3]))
    comparisons={}; raw={}; sims={}; oracles={}; hybrids={}; library_cmp={}
    ssbase=sse(base,yy)

    def score(name,uv,mask=None):
        if mask is None: mask=np.ones(len(b),bool)
        pp=base[mask].copy().astype(float); pp[...,2:]=uv
        truth=yy[mask]; ref=ssbase[mask]; hm=week[mask]
        a=sse(pp,truth); entry=metric(a); r0=metric(ref)
        e=(uv-truth[...,2:])/S[2:]; be=(truth[...,2:]-b[mask])/S[2:]
        sv,dv=speed_dir(uv); sy,dy=speed_dir(truth[...,2:]); good=(sv>.1)&(sy>.1)
        border=np.mean(e[:,~interior]**2,axis=(0,1)); inside=np.mean(e[:,interior]**2,axis=(0,1))
        bands={}
        for km,grid in grids.items():
            def weighted(v):
                return np.einsum('pq,npqv->v',grid.area,v*v,optimize=True)
            pc,pf=[weighted(v) for v in grid.parts(e)]; bc,bf=[weighted(v) for v in grid.parts(be)]
            bands[str(km)]=dict(coarse=pc.tolist(),fine=pf.tolist(),base_coarse=bc.tolist(),base_fine=bf.tolist(),
                                fraction_coarse_recovered=float(1-pc.sum()/bc.sum()))
        band9=bands['9']
        entry.update(delta=entry['score']-r0['score'],rmse_reduction=(1-np.array(entry['rmse'][2:])/r0['rmse'][2:]).tolist(),
                     fraction_margin=(entry['score']-r0['score'])/(.60-r0['score']),
                     uv_normalized_sse=float(np.square(e).sum()),uv_speed_rmse=float(np.sqrt(np.mean((sv-sy)**2))),
                     direction_mae=float(np.mean(np.abs((dv[good]-dy[good]+180)%360-180))),
                     direction_pixels=int(good.sum()),
                     bands_area_normalized_sse=bands,
                     band9_area_sse=[sum(band9[k]) for k in ('coarse','fine')],
                     baseline9_area_sse=[sum(band9[k]) for k in ('base_coarse','base_fine')],
                     fraction_coarse_recovered=band9['fraction_coarse_recovered'],
                     normalized_inside_rmse=np.sqrt(inside).tolist(),normalized_border_rmse=np.sqrt(border).tolist(),
                     elevation_rmse=[np.sqrt(np.mean(np.square(uv[:,reg==j]-truth[:,reg==j,2:]),axis=(0,1))).tolist() for j in range(3)],
                     gfs_speed_rmse=[metric(a[speed_group[mask]==j])['rmse'][2:] if (speed_group[mask]==j).any() else None for j in range(3)],
                     weekly={str(j):metric(a[hm==j])['score']-metric(ref[hm==j])['score'] for j in np.unique(hm)},
                     episode_delta={f'{w}h':{str(j):metric(a[codes==j])['score']-metric(ref[codes==j])['score'] for j in np.unique(codes)}
                                    for w in (24,72) for codes in [(h[mask]-start)//w]},
                     worst_omit=min(metric(a[hm!=j])['score']-metric(ref[hm!=j])['score'] for j in np.unique(hm)) if len(np.unique(hm))>1 else None)
        comparisons[name]=entry

    score('R28',b); score('R28/E1',b[test],test); score('GFS',g); score('GFS-clim',np.array(clim)); score('R14-stage',np.array(r14)[...,2:]);
    for name in ('pilot','full','reduced','flat'):
        p=ROOT/f'{name}.npz'
        if not p.exists(): continue
        with np.load(p,allow_pickle=False) as f:
            if str(f['source'])!=provenance(s): raise ValueError('Physics inputs provenance mismatch')
            mask=np.isin(t[ids],f['time']); np.testing.assert_array_equal(t[ids][mask],f['time']); uv=f['uv'].copy()
            if name not in ('pilot','flat'): assert mask.all()
            sims[name]=[float(np.median(f['seconds'])),float(np.max(f['seconds']))]
        score(f'WN1-{name}',uv,mask)
        if name=='pilot': score('R28-pilot',b[mask],mask); score('GFS-pilot',g[mask],mask)
        elif name=='flat':
            with np.load(ROOT/'pilot.npz',allow_pickle=False) as f:
                np.testing.assert_array_equal(t[ids][mask],f['time']); other=f['uv']
            sims['terrain_minus_flat_UV_RMS']=np.sqrt(np.square(other-uv).mean((0,1,2))).tolist()
        else: raw['direct' if name=='full' else 'reduced']=uv

    with np.load(ROOT/'library.npz',allow_pickle=False) as f:
        assert str(f['source'])==provenance(s) and str(f['exe'])==EXE_SHA
        bank=f['grid_uv']; m=Mesh(**json.loads(str(f['mesh']))); sims['library']=list(f['seconds'])
    for w in ('input','regional',9000,15000,27000,54000):
        library=np.stack([m.wrf(z,s) for z in response(bank,m.step,w)])
        for mode in ('floor','nearest','vector'):
            key=f'lib-{w}-{mode}'; pred=np.stack([predict(a,library,mode=='vector',mode=='floor') for a in g]); score(key,pred)
            if 'direct' in raw: library_cmp[key]=np.sqrt(np.square(pred-raw['direct']).mean((0,1,2))).tolist()
            if w in ('input',27000) and mode!='vector': raw[key]=pred
    if 'direct' in raw and 'reduced' in raw:
        library_cmp['reduced']=np.sqrt(np.square(raw['reduced']-raw['direct']).mean((0,1,2))).tolist()

    dy,dx=np.gradient(s['dem'].astype(float),3000); uphill=g[...,0]*dx+g[...,1]*dy
    # Descriptors inspired by R14 (not a replay of its feature learner): uphill-scaled vector and local rotation.
    raw['relief-proxy']=g+np.stack((uphill*dx,uphill*dy),-1)
    try:
        from train.agent_a.round22.physics import operator, local_wind, spacing, apply as potential
    except ModuleNotFoundError:
        pass
    else:
        raw['R22-potential-9km-z300']=g+potential(operator(s['dem'],spacing(s),9000,300),local_wind(g))
    if 'direct' in raw and (ROOT/'reduced.npz').exists():
        with np.load(ROOT/'reduced.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(t[ids],f['time']); anchor=f['anchor']
        score('projection-anchor',anchor)
        raw['projection-anchor']=anchor
        controls=[raw[k]-g for k in ('relief-proxy','R22-potential-9km-z300','projection-anchor') if k in raw]
        for band,grid in [('all',None),('9km-coarse',grids[9])]:
            part=(lambda z:z) if grid is None else lambda z:grid.parts(z)[0]
            for physical in (False,True):
                features=controls+([raw['direct']-g] if physical else []); features=[part(f) for f in features]
                co=fit_features([f[train] for f in features],part(r)[train]); name=f'joint/{band}/'+('with-WN' if physical else 'no-WN')
                score(name,b[test]+(np.stack([a[test] for a in features],-1)*co).sum(-1),test)
                hybrids[name]=co.tolist()
    for key,p in raw.items():
        for dk,d in [('D',p-g),('P-B',p-b)]:
            oracles[f'{key}/{dk}/all']=signal(d,r)
            for k,z in grids.items():
                c,f=z.parts(d); rc,rf=z.parts(r)
                oracles[f'{key}/{dk}/{k}km-coarse']=signal(c,rc)
                oracles[f'{key}/{dk}/{k}km-fine']=signal(f,rf)
            for j in range(3): oracles[f'{key}/{dk}/speed{j}']=signal(d[speed_group==j],r[speed_group==j])
            for j in (False,True): oracles[f'{key}/{dk}/E{int(j)}']=signal(d[test==j],r[test==j])
            variants={'all':(d,r)}
            for k,z in grids.items():
                c,f=z.parts(d); rc,rf=z.parts(r); variants.update({f'{k}km-coarse':(c,rc),f'{k}km-fine':(f,rf)})
            for suffix,(a,z) in variants.items():
                for form in ('scalar','diag','matrix') if suffix=='all' else ('diag',):
                    name=f'{key}/{dk}/{suffix}/{form}'; co=fit(a[train],z[train],form); hybrids[name]=co.tolist()
                    score(name,apply(b[test],a[test],co),test)
    json_save('evaluation',dict(panel=comparisons,diagnostic_oracles=oracles,hybrid_coef=hybrids,
                                train_oof_hours=int(train.sum()),cost=sims,library_vs_direct_uv_rmse=library_cmp))
    with (ROOT/'RESULTS.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f); out.writerow(['design','hours','score','delta_r28','rmse_rh','rmse_t','rmse_u','rmse_v','speed_rmse','direction_mae','coarse_recovered','worst_week_omission'])
        for k,v in comparisons.items(): out.writerow([k,v['hours'],v['score'],v['delta'],*v['rmse'],v['uv_speed_rmse'],v['direction_mae'],v['fraction_coarse_recovered'],v['worst_omit']])
    print([(k,round(v['score'],8),round(v['delta'],8),v['hours']) for k,v in sorted(comparisons.items(),key=lambda a:a[1]['delta'],reverse=True)[:12]],flush=True)
