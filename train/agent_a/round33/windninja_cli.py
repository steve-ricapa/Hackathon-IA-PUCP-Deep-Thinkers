"""Local-only WindNinja 4.0.0 adapter; no general config passthrough."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
import rasterio
from rasterio.crs import CRS

from .geo import Mesh, speed_dir, interpolate

ROOT=Path('.private/experiments/round33')
EXE=Path('.private/tools/windninja/portable/bin/WindNinja_cli.exe')
EXE_SHA='3b168e9b2e57e830d295d76e87ac548018bf7e20f45a22c8af76a31b5a68a79f'


def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def raster(path,mesh,field):
    if not np.isfinite(field).all() or field.shape!=mesh.shape: raise ValueError('Invalid local raster')
    if path.suffix=='.asc':
        np.savetxt(path,field,fmt='%.9f',comments='',header=(f'ncols {mesh.shape[1]}\nnrows {mesh.shape[0]}\n'
                    f'xllcorner {mesh.x0}\nyllcorner {mesh.y1-mesh.step*mesh.shape[0]}\ncellsize {mesh.step}\nNODATA_value -9999'))
        path.with_suffix('.prj').write_text(CRS.from_epsg(mesh.epsg).to_wkt(version='WKT1_ESRI'),encoding='ascii')
    else:
        with rasterio.open(path,'w',driver='GTiff',height=mesh.shape[0],width=mesh.shape[1],count=1,
                           dtype='float32',crs=f'EPSG:{mesh.epsg}',transform=mesh.transform) as f:
            f.write(field.astype('float32'),1); f.set_band_unit(1,'m')


def execute(exe,cfg,wd,timeout):
    env=os.environ.copy()
    env.update(PROJ_NETWORK='OFF',GDAL_PAM_ENABLED='NO',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='',
               GDAL_HTTP_PROXY='http://127.0.0.1:65536',GDAL_HTTPS_PROXY='http://127.0.0.1:65536',
               HTTP_PROXY='http://127.0.0.1:65536',HTTPS_PROXY='http://127.0.0.1:65536',ALL_PROXY='http://127.0.0.1:65536',NO_PROXY='')
    tick=perf_counter()
    with (wd/'stdout.log').open('wb') as out,(wd/'stderr.log').open('wb') as err:
        p=subprocess.run([str(exe.resolve()),str(cfg.resolve())],cwd=wd.resolve(),env=env,stdout=out,stderr=err,
                         timeout=timeout,check=False)
    text='\n'.join((wd/k).read_text(encoding='utf-8',errors='replace') for k in ('stdout.log','stderr.log'))
    checked=re.sub(r'^ERROR 1: (?:Unsupported proxy syntax|Could not resolve proxy)[^\r\n]*127\.0\.0\.1:65536[^\r\n]*$', '', text, flags=re.M)
    if p.returncode or re.search(r'not converg|failed to converge|\bexception\b|^ERROR\b',checked,re.I|re.M) or 'done!' not in text:
        raise RuntimeError(f'WindNinja status {p.returncode}; logs in {wd}: {text[-2400:]}')
    return perf_counter()-tick


def read_pair(wd,mesh):
    names={}
    for p in wd.glob('*.asc'):
        k=re.search(r'_([uv])(?:_proj)?\.asc$',p.name,re.I)
        if k and 'geog' not in p.name:
            if k[1] in names: raise ValueError('Ambiguous vector files')
            names[k[1]]=p
    if set(names)!={'u','v'}: raise ValueError(f'No projected vector pair: {[p.name for p in wd.glob("*.asc")]}')
    fields=[]; metas=[]
    for name in ('u','v'):
        with rasterio.open(names[name]) as f:
            a=f.read(1,masked=True); g=f.transform
            if a.mask.any() or not np.isfinite(a).all() or g.b or g.d or g.a<=0 or g.e>=0 or not np.isclose(g.a,-g.e):
                raise ValueError('Invalid WindNinja output grid')
            if f.crs is None or f.crs.to_epsg()!=mesh.epsg: raise ValueError('Unexpected CRS')
            metas.append(Mesh(mesh.epsg,g.c,g.f,g.a,(f.height,f.width))); fields.append(a.data)
    if metas[0]!=metas[1]: raise ValueError('Incompatible vector grids')
    a=np.stack(fields,-1); src=metas[0]
    if src!=mesh:
        x,y=mesh.xy(); i,j=src.xy()
        if (x<i.min()-src.step*.51).any() or (x>i.max()+src.step*.51).any() or (y<j.min()-src.step*.51).any() or (y>j.max()+src.step*.51).any():
            raise ValueError(f'Output does not cover solver centers: {src}, {mesh}')
        a=interpolate(j[:,0],i[0],a,y,x,clamp=True)
    return a


class Engine:
    def __init__(self,exe=EXE,root=ROOT,provenance='synthetic'):
        self.exe=Path(exe); self.root=Path(root); self.provenance=provenance
        self.sha=digest(exe)
        if self.sha!=EXE_SHA: raise ValueError('Executable not the audited Windows release')

    def simulate(self,mesh,dem,*,uv=None,uniform=None,tag='',momentum=False,alpha=None,solver_step=None):
        if (uv is None)==(uniform is None): raise ValueError('Choose one initialization')
        if uv is not None and (uv.shape!=(*mesh.halo().shape,2) or not np.isfinite(uv).all()): raise ValueError('Require one-cell wind halo')
        if uniform is not None and (not np.isfinite(uniform).all() or not 0<uniform[0]<=100 or not 0<=uniform[1]<360): raise ValueError('Invalid uniform wind')
        args=dict(num_threads=4,elevation_file='dem.tif',input_speed_units='mps',output_speed_units='mps',
                  input_wind_height=10,units_input_wind_height='m',output_wind_height=10,units_output_wind_height='m',
                  vegetation='grass',diurnal_winds='false',non_neutral_stability='false',
                  mesh_resolution=mesh.step,units_mesh_resolution='m',ascii_out_resolution=mesh.step,
                  units_ascii_out_resolution='m',write_ascii_output='true',ascii_out_proj='true',ascii_out_uv='true',
                  write_goog_output='false',write_shapefile_output='false',write_farsite_atm='false',output_path='out')
        if uniform is not None:
            args.update(initialization_method='domainAverageInitialization',input_speed=float(uniform[0]),input_direction=float(uniform[1]))
        else:
            args.update(initialization_method='griddedInitialization',input_speed_grid='speed.asc',input_dir_grid='direction.asc')
        if momentum:
            # This release conflicts on *presence* of the stability option, even false.
            args.pop('non_neutral_stability')
            args.update(momentum_flag='true',number_of_iterations=300)
        if solver_step is not None:
            if not momentum or solver_step!=1500: raise ValueError('Only the predeclared CFD refinement is enabled')
            args['mesh_resolution']=solver_step
        if alpha is not None:
            if momentum or not 0<alpha<=5: raise ValueError('Unsupported stability setup')
            args.update(non_neutral_stability='true',alpha_stability=float(alpha))
        meta=dict(mesh=vars(mesh),cli=args,exe=self.sha,tag=tag,source=self.provenance,
                  code={k:digest(Path(__file__).with_name(k)) for k in ('windninja_cli.py','geo.py')})
        enc=json.dumps(meta,sort_keys=True); h=hashlib.sha256(enc.encode())
        for a in (dem,uv):
            if a is not None: h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
        dest=self.root/'sim'/h.hexdigest(); out=dest/'result.npz'
        if out.exists():
            with np.load(out,allow_pickle=False) as f:
                if str(f['meta'])!=enc or f['uv'].shape!=(*mesh.shape,2) or not np.isfinite(f['uv']).all(): raise ValueError('Invalid cache')
                return f['uv'],float(f['seconds']),True
        # An earlier failed attempt is preserved, not overwritten.
        from tempfile import mkdtemp
        dest.mkdir(parents=True,exist_ok=True); wd=Path(mkdtemp(prefix='attempt-',dir=dest)).resolve(); (wd/'out').mkdir()
        raster(wd/'dem.tif',mesh,dem)
        if uv is not None:
            s,a=speed_dir(uv); raster(wd/'speed.asc',mesh.halo(),s); raster(wd/'direction.asc',mesh.halo(),a)
        cfg=wd/'run.cfg'; cfg.write_text(''.join(f'{k} = {v}\n' for k,v in args.items()),encoding='ascii')
        seconds=execute(self.exe,cfg,wd,180 if momentum else 75)
        field=read_pair(wd/'out',mesh)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=dest,suffix='.npz',delete=False) as f:
            np.savez_compressed(f,uv=field,meta=enc,seconds=seconds); tmp=f.name
        Path(tmp).replace(out)
        return field,seconds,False
