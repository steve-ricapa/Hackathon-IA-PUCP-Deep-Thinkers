"""Closed factorial on the R33 mass solver and exact read-only M00 replay."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np

from train.agent_a.round33 import windninja_cli as wn
from train.agent_a.round33.data import CUTS, load
from train.agent_a.round33.geo import Mesh, official_mesh, speed_dir, interpolate
from train.agent_a.round33.run import provenance
from .run import ROOT, write
from .solar_geometry import civil, solar

# Provenance embedded in all 191 archived full R33 mechanical runs.
M00_CODE={'geo.py':'1bb70bb4369df2ab4c07c5358e313f08f1ee90e83bdd35708358548e9e0be6c0',
          'windninja_cli.py':'be2a4ec56fbc769ccfcda5b0431b8d6bd3575c2af2fb58a19b75d663b13a2006'}


def base_args(m):
    return dict(num_threads=4,elevation_file='dem.tif',input_speed_units='mps',output_speed_units='mps',
                input_wind_height=10,units_input_wind_height='m',output_wind_height=10,units_output_wind_height='m',vegetation='grass',
                diurnal_winds='false',non_neutral_stability='false',mesh_resolution=m.step,units_mesh_resolution='m',
                ascii_out_resolution=m.step,units_ascii_out_resolution='m',write_ascii_output='true',ascii_out_proj='true',
                ascii_out_uv='true',write_goog_output='false',write_shapefile_output='false',write_farsite_atm='false',output_path='out',
                initialization_method='griddedInitialization',input_speed_grid='speed.asc',input_dir_grid='direction.asc')


def options(t, thermal=False, stable=False, temp=None, cloud=.5, alpha=None):
    if alpha is not None and (not stable or not 0<float(alpha)<=5): raise ValueError('Invalid alpha')
    if not 0<=float(cloud)<=1: raise ValueError('Invalid cloud scenario')
    a=dict(diurnal_winds=str(bool(thermal)).lower(),non_neutral_stability=str(bool(stable)).lower())
    if thermal:
        if temp is None or not 180<float(temp)<350: raise ValueError('Expected kelvin')
        a.update(uni_air_temp=float(temp),air_temp_units='K')
    if alpha is not None: a['alpha_stability']=float(alpha)
    if thermal or (stable and alpha is None):
        l=civil(t)
        a.update(uni_cloud_cover=float(cloud),cloud_cover_units='fraction',year=l.year,month=l.month,day=l.day,hour=l.hour,minute=l.minute,time_zone='America/Lima')
    return a


def factorial(f):
    m,t,s,i=np.asarray(f,dtype=float)
    d=np.stack((t-m,s-m,i-t-s+m))
    np.testing.assert_allclose(d.sum(0),i-m,atol=2e-13,rtol=0)
    return d


def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


class Engine:
    def __init__(self, source, exe=wn.EXE):
        self.exe=Path(exe); self.source=source
        self.sha=wn.Engine(exe=exe).sha
        zones=self.exe.resolve().parent.parent/'share/windninja/date_time_zonespec.csv'
        with zones.open(newline='',encoding='ascii') as f:
            row,=[r for r in csv.reader(f) if r and r[0]=='America/Lima']
        if row[5:7]!=['-05:00:00','+00:00:00']: raise ValueError('Unexpected Lima offset')
        self.zones=wn.digest(zones)

    def simulate(self,m,z,uv,t,*,legacy=False,**flags):
        if z.shape!=m.shape or uv.shape!=(*m.halo().shape,2) or not np.isfinite(z).all() or not np.isfinite(uv).all():
            raise ValueError('Bad DEM or wind halo')
        args=base_args(m); args.update(options(t,**flags))
        code={}; tag=str(t)
        meta=dict(mesh=vars(m),cli=args,exe=self.sha,tag=tag,source=self.source,code=code)
        if legacy:
            if flags: raise ValueError('Only M00 can replay the legacy cache')
            code.update(M00_CODE)
        else:
            # Normalize source newlines for the new cache; do not touch the original key.
            for p in (Path(__file__),Path(__file__).with_name('solar_geometry.py'),Path(wn.__file__),Path(wn.__file__).with_name('geo.py')):
                code[p.name]=hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            meta.update(zones=self.zones,dem=hash_array(z),forcing=hash_array(uv))
        enc=json.dumps(meta,sort_keys=True); h=hashlib.sha256(enc.encode())
        for a in (z,uv): h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
        dest=(wn.ROOT if legacy else ROOT)/'sim'/h.hexdigest(); out=dest/'result.npz'
        if out.is_file():
            with np.load(out,allow_pickle=False) as f:
                field,sec=f['uv'],float(f['seconds'])
                if str(f['meta'])!=enc or field.shape!=(*m.shape,2) or not np.isfinite(field).all() or not np.isfinite(sec) or sec<=0:
                    raise ValueError('Invalid simulation cache')
                return field,sec,True
        if legacy: raise FileNotFoundError(f'M00 cache mismatch; refusing to rerun {tag}: {dest.name}')
        dest.mkdir(parents=True,exist_ok=True); wd=Path(mkdtemp(prefix='attempt-',dir=dest)); (wd/'out').mkdir()
        wn.raster(wd/'dem.tif',m,z); speed,direction=speed_dir(uv)
        wn.raster(wd/'speed.asc',m.halo(),speed); wn.raster(wd/'direction.asc',m.halo(),direction)
        cfg=wd/'run.cfg'; cfg.write_text(''.join(f'{k} = {v}\n' for k,v in args.items()),encoding='ascii')
        sec=wn.execute(self.exe,cfg,wd,75); field=wn.read_pair(wd/'out',m)
        np.savez_compressed(wd/'result.npz',uv=field,meta=enc,seconds=sec); (wd/'result.npz').replace(out)
        return field,sec,False


def pilot_ids(t,x,s):
    _,h,e,_=solar(t,s['wrf_lats'].mean(),s['wrf_lons'].mean())
    flow=x[...,2:].mean((1,2)); speed,d=speed_dir(flow)
    phase=np.where(e<0,2,np.where(h<12,0,1)); q=np.floor(d/90).astype(int)
    chosen=[]
    for a,b in zip(CUTS[:-1],CUTS[1:]):
        ids=np.flatnonzero((t>=np.datetime64(a))&(t<np.datetime64(b))&(t.astype(int)%3==0))
        pos=np.argsort(np.argsort(speed[ids],kind='stable'),kind='stable')/(len(ids)-1)
        for j in range(12):
            target=np.datetime64(a,'h')+np.timedelta64(24*(j%7+3)+12,'h')
            dist=np.abs(pos-(.15,.50,.85)[(j+j//3)%3])+.35*(q[ids]!=j//3)+2*(phase[ids]!=j%3)
            dist+=.12*np.abs((t[ids]-target).astype(int))/336
            dist[np.isin(ids,chosen)]=np.inf; chosen.append(int(ids[np.argmin(dist)]))
    return np.array(sorted(chosen))


def temps(x,s):
    lo,la=np.meshgrid(s['wrf_lons'],s['wrf_lats'])
    z=interpolate(s['gfs_lats'],s['gfs_lons'],x[...,1],la,lo)
    inner=(np.abs(la-la.mean())<=np.ptp(la)/4)&(np.abs(lo-lo.mean())<=np.ptp(lo)/4)
    return float(np.average(z,weights=np.cos(np.deg2rad(la)))),float(z.mean()),float(np.median(z[inner]))


def smoke():
    e=Engine('synthetic-r34'); m=Mesh(32718,300000,8800000,3000,(30,24)); yy,xx=np.indices(m.shape)
    flat=np.full(m.shape,1400.); dem={'flat':flat,'slope':flat+80*(xx-11),
            'mountain':flat+950*np.exp(-((xx-11)**2+(yy-14)**2)/21), 'opposite':flat+900-75*np.abs(xx-11)}
    h=m.halo(); uv=np.broadcast_to([2.5,1.],(*h.shape,2)).copy()
    ts=np.array(['2024-04-14T13','2024-04-14T17','2024-04-14T21','2024-04-15T03'],dtype='datetime64[h]')
    results={}
    for k,z in dem.items():
        neutral,_,_=e.simulate(m,z,uv,ts[0]); vals=[]
        for t in ts:
            f,sec,hit=e.simulate(m,z,uv,t,thermal=True,temp=292)
            delta=f.astype(float)-neutral
            vals.append(dict(rms=float(np.sqrt(np.mean(delta**2))),east=float(delta[4:-4,4:-4,0].mean()),
                             west_half_e=float(delta[4:-4,4:10,0].mean()),east_half_e=float(delta[4:-4,14:-4,0].mean()),seconds=sec,hit=hit))
        results[k]=vals
    z=dem['mountain']; ref,_,_=e.simulate(m,z,uv,ts[0]); sens={}
    for alpha in (.5,1.,2.,None):
        f,_,_=e.simulate(m,z,uv,ts[0],stable=True,alpha=alpha); sens[str(alpha)]=float(np.sqrt(np.mean((f-ref)**2)))
    if sens['1.0']>1e-6 or max(v['rms'] for v in results['slope'])<.02 or max(v['rms'] for v in results['flat'])>.1:
        raise ValueError(f'Thermal/neutral smoke: {results}, {sens}')
    f,_,hit=e.simulate(m,z,uv,ts[0],stable=True,alpha=1.); assert hit
    results['stable_rms']=sens; write('smoke',results); print(results,flush=True)


def official(mode):
    t,x,_,s=load(labels=False); m,z,ext=official_mesh(s); h=m.halo(); e=Engine(provenance(s)); clock=perf_counter()
    if not (ROOT/'smoke.json').exists(): raise ValueError('Run smoke first')
    ids=pilot_ids(t,x,s) if mode=='pilot' else np.flatnonzero((t>=np.datetime64(CUTS[0]))&(t.astype(int)%3==0))
    with np.load(wn.ROOT/'full.npz',allow_pickle=False) as f:
        expected=f['uv']; tt=f['time']; assert str(f['source'])==e.source and np.all(np.isin(t[ids],tt))
    main=[{},dict(thermal=True),dict(stable=True),dict(thermal=True,stable=True)]
    fs=[]; times=[]; hits=[]; sens={}
    ip=pilot_ids(t,x,s)
    probe=set(ip[::3]) if mode=='pilot' else set()
    for j,k in enumerate(ids):
        uv=h.gfs(x[k,...,2:],s); ktemp,plain,central=temps(x[k],s)
        r=[e.simulate(m,z,uv,t[k],legacy=True)]
        np.testing.assert_array_equal(m.wrf(r[0][0],s),expected[np.searchsorted(tt,t[k])])
        for flags in main[1:]: r.append(e.simulate(m,z,uv,t[k],temp=ktemp,**flags))
        a,ts,hi=zip(*r); fs.append(np.stack([m.wrf(v,s) for v in a])); times.append(ts); hits.append(hi)
        if k in probe:
            cases={f'{kind}/cloud{c}':dict(cloud=c,**flags) for kind,flags in zip(('T','S','TS'),main[1:]) for c in (0.,1.)}
            cases.update({f'S/alpha{al}':dict(stable=True,alpha=al) for al in (.5,1.,2.)})
            vals={name:e.simulate(m,z,uv,t[k],temp=ktemp,**flags) for name,flags in cases.items()}
            vals.update(T_plain=e.simulate(m,z,uv,t[k],thermal=True,temp=plain),T_central=e.simulate(m,z,uv,t[k],thermal=True,temp=central))
            sens[str(t[k])] = dict(temperature=[ktemp,plain,central])
            for name,(v,sec,hit) in vals.items():
                q=2 if name.startswith('S/') else 3 if name.startswith('TS/') else 1
                diff=m.wrf(v,s)-fs[-1][q].astype(float)
                sens[str(t[k])][name]=dict(delta_rms=float(np.sqrt(np.mean(diff**2))),seconds=sec,hit=hit,
                                           neutral_rms=float(np.sqrt(np.mean((m.wrf(v,s)-fs[-1][0])**2))))
        if j%24==0: print(mode,j+1,len(ids),flush=True)
    fields=np.stack(fs); factorial(fields.swapaxes(0,1))
    np.savez_compressed(ROOT/f'{mode}.npz',uv=fields,time=t[ids],seconds=times,hits=hits,dem=hash_array(z),source=e.source,exe=e.sha,zones=e.zones)
    write(mode,dict(hours=len(ids),cost_columns=['M00','M10','M01','M11'],seconds=np.sum(times,0).tolist(),
                    median_seconds=np.median(times,0).tolist(),p95_seconds=np.percentile(times,95,axis=0).tolist(),
                    max_seconds=np.max(times,0).tolist(),hits=np.sum(hits,0).tolist(),wall_seconds=perf_counter()-clock,
                    epsg=m.epsg,shape=list(m.shape),replica=int(ext.sum()),dem=hash_array(z),exe=e.sha,zones=e.zones,sensitivity=sens))
    print(mode,len(ids),np.sum(hits,0).tolist(),perf_counter()-clock,flush=True)
