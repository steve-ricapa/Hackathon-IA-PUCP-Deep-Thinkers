"""R34 early-only entry points; no C folds are exposed."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT=Path('.private/experiments/round34')


def write(name, value):
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/f'{name}.json'; tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)


def panel(labels):
    from train.agent_a.round33.data import load, cache
    t,x,y,s=load(labels=labels)
    splits=[cache(t,k) for k in (0,1)]
    ids=np.concatenate([p[0] for p in splits]); b=np.concatenate([p[1] for p in splits]); r14=np.concatenate([p[2] for p in splits]);
    assert b.shape==r14.shape==(len(ids),70,35,4) and np.isfinite(b).all()
    return t,x,y,s,ids,b,r14


def diagnostics():
    from .diagnostics import grids, remap, temporal, stratify, turns
    t,x,y,s,ids,b_all,_=panel(True); g=grids(s)
    keep=t[ids].astype(int)%3==0; ix=ids[keep]; b=b_all[keep,...,2:].astype(float); ys=y[ix,...,2:].astype(float)
    xw=remap(x[ix,...,2:],s); report={}
    for name,m in [('combined',np.ones(len(ix),bool)),('E0',t[ix]<np.datetime64('2024-04-21')),('E1',t[ix]>=np.datetime64('2024-04-21'))]:
        report[name]=dict(temporal=temporal(t[ix][m],ys[m]-b[m],g),
                          temporal_with_daily=temporal(t[ix][m],ys[m]-b[m],g,daily=True),
                          direction_changes=turns(t[ix][m],b[m],ys[m],xw[m]),
                          strata=stratify(t[ix][m],b[m],ys[m],xw[m],s,g[9]))
    write('diagnostics',report)
    write('solar_hourly',stratify(t[ids],b_all[...,2:].astype(float),y[ids,...,2:].astype(float),remap(x[ids,...,2:],s),s,g[9]))
    print({k: {n:round(v['fraction'],5) for n,v in p['temporal'].items()} for k,p in report.items()},flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('diagnostics','smoke','pilot','full','bank','evaluate','predict','lags','audit-mechanisms'))
    mode=p.parse_args().mode
    if mode=='diagnostics': diagnostics()
    elif mode in ('smoke','pilot','full'):
        from .thermal import smoke, official
        if mode=='smoke': smoke()
        else: official(mode)
    elif mode=='audit-mechanisms':
        from .mechanisms import audit
        audit()
    elif mode=='bank':
        from .stability import bank
        bank()
    else:
        from .campaign import evaluate, predict, lags
        {'evaluate':evaluate,'predict':predict,'lags':lags}[mode]()


if __name__=='__main__':
    main()
