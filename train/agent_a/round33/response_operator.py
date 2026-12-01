"""Probe linearity, boundary handling and available optional solvers."""
from subprocess import TimeoutExpired

import numpy as np


def relative(a,b): return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-9))


def basis(h):
    """Six fixed low spatial modes per velocity component on the solver halo."""
    u,v=np.meshgrid(np.linspace(-1,1,h.shape[1]),np.linspace(-1,1,h.shape[0]))
    b=np.stack((np.ones_like(u),u,v,u*v,u*u,v*v),-1)
    q=np.linalg.qr(b.reshape(-1,6))[0].reshape(*h.shape,6)*np.sqrt(u.size)
    buf=np.zeros((12,*h.shape,2))
    buf[:6,...,0]=q.transpose(2,0,1); buf[6:,...,1]=q.transpose(2,0,1)
    return buf


def reduced(engine,m,dem,t,x,s):
    from .data import CUTS
    from .windninja_cli import ROOT
    h=m.halo(); q=basis(h); ref=np.broadcast_to([4.,0.],(*h.shape,2)).copy()
    f0,dt,_=engine.simulate(m,dem,uv=ref,tag='wn3-ref'); delta0=f0-ref[1:-1,1:-1]
    dd=[]; times=[dt]
    for j,p in enumerate(q):
        plus,a,_=engine.simulate(m,dem,uv=ref+.5*p,tag=f'wn3-{j}-plus')
        minus,b,_=engine.simulate(m,dem,uv=ref-.5*p,tag=f'wn3-{j}-minus')
        dd.append(plus-minus-p[1:-1,1:-1]); times.extend((a,b))
    ids=np.flatnonzero((t>=np.datetime64(CUTS[0]))&(t.astype('int64')%3==0)); out=[]; anchor=[]
    for j in ids:
        g=h.gfs(x[j,...,2:],s); w=np.einsum('kijv,ijv->k',q,g-ref)/np.prod(h.shape)
        a=g[1:-1,1:-1]; anchor.append(m.wrf(a,s)); out.append(m.wrf(a+delta0+np.einsum('k,kijv->ijv',w,dd),s))
    np.savez_compressed(ROOT/'reduced.npz',uv=np.stack(out),anchor=np.stack(anchor),time=t[ids],seconds=times,
                        source=engine.provenance,exe=engine.sha)
    return {'simulations':len(times),'median_s':float(np.median(times)),'rank':len(q),'hours':len(ids)}


def probe(e,m,dem,t,x,s,mode):
    from .run import json_save,sample
    from .geo import official_mesh
    ids=sample(t,x); h=m.halo()
    p=h.gfs(x[ids[1],...,2:],s); q=h.gfs(x[ids[-2],...,2:],s)
    def run(a,tag,**kw):
        f,dt,_=e.simulate(m,dem,uv=a,tag=tag,**kw); return f,dt
    if mode=='operator':
        y,dt=run(p,'linear-p'); z,_=run(q,'linear-q'); pq,_=run(p+q,'linear-sum')
        modest,_=run(.5*p,'linear-half'); strong,_=run(2*p,'linear-double')
        rp,dp=run(.1*p,'linear-near-calm')
        out=dict(add=relative(pq,y+z),half=relative(modest,.5*y),double=relative(strong,2*y),
                 near_calm=relative(rp,.1*y),seconds=[dt,dp])
    elif mode=='reduced':
        import json
        check=json.loads((e.root/'operator.json').read_text())
        if max(check[k] for k in ('add','half','double','near_calm'))>=.05: raise ValueError('Linearity probe failed')
        out=reduced(e,m,dem,t,x,s)
    elif mode=='cfd':
        out={}
        for d in (0,90,180,270):
            u,_,_=e.simulate(m,dem,uniform=(5,d),tag=f'lib-{d}')
            try:
                c,sec,_=e.simulate(m,dem,uniform=(5,d),tag=f'cfd-1500-{d}',momentum=True,solver_step=1500)
            except (RuntimeError,ValueError,OSError,TimeoutExpired) as exc:
                out['failed']={'direction':d,'error':str(exc)[-1800:]}; break
            out[str(d)]=[relative(c,u),sec]
    else:
        y,dt=run(p,'sensitivity-base'); out=dict(mass_seconds=dt)
        mp,dem_pad,_=official_mesh(s,pad=2); hp=mp.halo()
        pad,tp,_=e.simulate(mp,dem_pad,uv=hp.gfs(x[ids[1],...,2:],s),tag='boundary-pad-6km')
        a,b=m.wrf(y,s),mp.wrf(pad,s); err=np.square(a-b)
        out.update(pad_seconds=tp,pad_interior_rms=float(np.sqrt(err[3:-3,3:-3].mean())),
                   pad_full_rms=float(np.sqrt(err.mean())))
        for alpha in (.5,2.):
            f,t1=run(p,f'alpha-{alpha}',alpha=alpha)
            out[f'alpha-{alpha}']=[relative(f,y),t1]
        for d in (0,90,180,270):
            u,t2,_=e.simulate(m,dem,uniform=(5,d),tag=f'lib-{d}')
            try:
                c,t3,_=e.simulate(m,dem,uniform=(5,d),tag=f'cfd-{d}',momentum=True)
            except (RuntimeError,ValueError,OSError,TimeoutExpired) as exc:
                out['cfd']={'failed_direction':d,'error':str(exc)[-1800:]}; break
            out[f'cfd-{d}']=[relative(c,u),t2,t3]
    json_save(mode,out); return out
