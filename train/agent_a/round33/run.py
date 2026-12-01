"""Physical smoke, 24-hour sampling, full early panel and directional library."""
import argparse
import hashlib
import json

import numpy as np

from .data import CUTS, load
from .geo import Mesh, components, official_mesh, rotate, speed_dir, interpolate
from .windninja_cli import Engine, ROOT
from .wind_library import predict, response


def json_save(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/f'{name}.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')


def smoke():
    e=Engine(); m=Mesh(32718,300000,8800000,3000,(30,24)); flat=np.full(m.shape,1000.); y,x=np.indices(m.shape)
    z=flat+950*np.exp(-((x-11)**2+(y-14)**2)/21)
    results={}; a,b=m.ll(); gamma=float(m.gamma(a.mean(),b.mean()))
    for d in (0,90,180,270):
        f,t,c=e.simulate(m,flat,uniform=(5,d)); mu=f[3:-3,3:-3].mean((0,1))
        expect=rotate(components(5,d),gamma)
        if np.linalg.norm(mu-expect)>.03: raise ValueError(f'Flat direction {d} disagrees with true-to-grid convention: {mu}, {expect}')
        results[f'flat{d}']=[mu.tolist(),expect.tolist(),t,c]
    bank=[]
    for s in (2,5,10):
        f,t,c=e.simulate(m,z,uniform=(s,270)); bank.append(f/s)
        if np.std(f,axis=(0,1)).max()<.015: raise ValueError('No terrain response')
        results[f'mountain{s}']=[f.std((0,1)).tolist(),t,c]
    results['uniform_scale_rms']=[float(np.sqrt(np.mean((g-bank[1])**2))) for g in bank]
    y,x=np.indices(m.halo().shape)-1; a=np.stack((3+x/8,y/20),-1)
    f,t,c=e.simulate(m,flat,uv=a); err=float(np.sqrt(np.mean((f-a[1:-1,1:-1])**2)))
    if err>.10 or f[...,0].std()<.5: raise ValueError('Gridded plane spatial response failed')
    results['grid']=[err,t,c]
    g=m.halo(); lo,la=g.ll(); aa=rotate(np.broadcast_to([4.,1.],(*g.shape,2)),g.gamma(lo,la))
    f,t,c=e.simulate(m,flat,uv=aa); lo,la=m.ll(); err=float(np.sqrt(np.mean((rotate(f,-m.gamma(lo,la))-[4,1])**2)))
    if err>.04: raise ValueError('Gridded true direction failed')
    results['grid_rotation']=[err,t,c]
    f1,t1,c1=e.simulate(m,flat,uv=aa); np.testing.assert_array_equal(f,f1); assert c1
    json_save('smoke',results); print(results,flush=True)


def sample(t,x):
    hour=t.astype('int64'); su=np.linalg.norm(x[...,2:].mean((1,2)),axis=-1)
    _,d=speed_dir(x[...,2:].mean((1,2))); di=np.floor(d/90).astype(int)
    gr=np.hypot(np.diff(x[...,1],axis=1).mean((1,2)),np.diff(x[...,1],axis=2).mean((1,2)))
    keep=[]
    for a,b in zip(CUTS[:-1],CUTS[1:]):
        ids=np.flatnonzero((t>=np.datetime64(a))&(t<np.datetime64(b))&(hour%3==0))
        sp=np.argsort(np.argsort(su[ids]))/(len(ids)-1); gp=np.argsort(np.argsort(gr[ids]))/(len(ids)-1)
        used=[]
        for r in range(12):
            dist=np.abs(sp-(.12,.5,.88)[r//4])+.25*(di[ids]!=r%4)+.15*(hour[ids]%24//12!=(r+r//4)%2)+.15*np.abs(gp-(.2 if r%2 else .8))
            dist[used]=np.inf; used.append(int(np.argmin(dist)))
        keep.extend(ids[used])
    return np.array(sorted(keep))


def provenance(s):
    h=hashlib.sha256()
    for k in sorted(s): h.update(k.encode()); h.update(np.ascontiguousarray(s[k]).tobytes())
    return h.hexdigest()


def official(mode):
    if not (ROOT/'smoke.json').exists(): raise ValueError('Run WN0 first')
    t,x,_,s=load(); m,z,ext=official_mesh(s); halo=m.halo(); e=Engine(provenance=provenance(s))
    lon,lat=np.meshgrid(s['wrf_lons'],s['wrf_lats']); gamma=m.gamma(lon,lat)
    uv=np.broadcast_to([3.,-4.],(*lon.shape,2)); lo,la=m.ll(); uniform=rotate(np.broadcast_to([3.,-4.],(*m.shape,2)),m.gamma(lo,la))
    np.testing.assert_allclose(m.wrf(uniform,s),uv,atol=.001,rtol=0)
    json_save('geometry',dict(mesh=vars(m),exterior=int(ext.sum()),max_abs_gamma=float(np.max(np.abs(gamma)))))
    if mode in ('library','operator','sensitivity','reduced','cfd'):
        if mode=='library':
            bank=[e.simulate(m,z,uniform=(5,d),tag=f'lib-{d}') for d in range(0,360,30)]
            field=np.stack([m.wrf(f,s) for f,_,_ in bank]); np.savez_compressed(ROOT/'library.npz',uv=field,grid_uv=np.stack([f for f,_,_ in bank]),seconds=[t for _,t,_ in bank],
                      source=e.provenance,mesh=json.dumps(vars(m)),exe=e.sha)
            print('library',field.shape,[round(t,3) for _,t,_ in bank],flush=True); return
        from .response_operator import probe
        print(probe(e,m,z,t,x,s,mode),flush=True); return
    ids=sample(t,x) if mode in ('pilot','flat') else np.flatnonzero((t>=np.datetime64(CUTS[0]))&(t.astype('int64')%3==0))
    if mode=='flat': z=np.full_like(z,z.mean())
    fs=[]; ts=[]; hits=[]
    for j,k in enumerate(ids):
        f,dt,hit=e.simulate(m,z,uv=halo.gfs(x[k,...,2:],s),tag=str(t[k]))
        fs.append(m.wrf(f,s)); ts.append(dt); hits.append(hit)
        if j%24==0: print(mode,j,len(ids),flush=True)
    np.savez_compressed(ROOT/f'{mode}.npz',uv=np.stack(fs),time=t[ids],seconds=ts,hits=hits,source=e.provenance)
    print(mode,len(ids),float(np.median(ts)),float(np.max(ts)),sum(hits),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('smoke','pilot','full','library','operator','sensitivity','reduced','flat','cfd','evaluate')); args=p.parse_args()
    if args.mode=='smoke': smoke()
    elif args.mode=='evaluate':
        from .diagnostics import evaluate
        evaluate()
    else: official(args.mode)
