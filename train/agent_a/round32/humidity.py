"""Diagnostic one-step transfer of an OOF humidity/temperature correction."""
from time import perf_counter

import numpy as np

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import episodes, ridge, setup
from train.shared.geo import bilinear
from .common import ROOT, evaluate, inputs, reference, summarize
from .seasonal import sun


def features(x,h,static):
    spatial=bilinear(x,static).mean((1,2))/S
    # Only consecutive historical rows within a trailing UTC window.
    first=np.searchsorted(h,h-24,'left'); last=np.arange(len(h)); cs=np.r_[np.zeros((1,4)),np.cumsum(spatial,axis=0)]
    avg=(cs[last]-cs[first])/np.maximum(last-first,1)[:,None]
    delta=np.where((last>first)[:,None],spatial-avg,0)
    solar=sun(h,static['wrf_lats'].mean(),static['wrf_lons'].mean()); phase=h%24*np.pi/12
    return np.column_stack((solar,np.cos(phase),np.sin(phase),spatial,delta))


def main():
    tick=perf_counter(); d,m=inputs(); grid=Grid(d.static,27)
    _,a,_,h,_=setup(d,'E0'); _,b,_,_,t0=setup(d,'E1')
    r0=reference(d,'E0',m); r1=reference(d,'E1',m)
    keep=h[a]<t0-24; a,r0=a[keep],r0[keep]
    y=grid.down((d.y[a,...,:2]-r0[...,:2])/S[:2]).reshape(len(a),-1)
    f=features(d.x,h,d.static); x,q=f[a],f[b]; mu,sd=x.mean(0),x.std(0).clip(.02)
    x,q=((x-mu)/sd).clip(-3,3),((q-mu)/sd).clip(-3,3)
    base=evaluate(r1,d.y[b]); designs={'mean':np.broadcast_to(y.mean(0),(len(b),y.shape[1])),
                                       'solar':ridge(x[:,:3],y,q[:,:3]),'current':ridge(x[:,:7],y,q[:,:7]),
                                       'trailing':ridge(x,y,q)}
    rows={'r28':dict(sse=base.tolist())}
    for n,z in designs.items():
        p=r1.copy(); p[...,:2]+=.25*grid.up(z.reshape(len(b),*grid.shape,2))*S[:2]
        ss=evaluate(p,d.y[b]); c,f=grid.parts((p[...,:2]-d.y[b,...,:2])/S[:2]);
        rows[n]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                     episodes={w:episodes(ss,base,h[b],t0,w) for w in (24,72,168)})
    panel={n:summarize([r['sse']]) for n,r in rows.items()}
    write(ROOT/'humidity.json',dict(rows=rows,panel=panel,seconds=perf_counter()-tick,n_fit=len(a)))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
