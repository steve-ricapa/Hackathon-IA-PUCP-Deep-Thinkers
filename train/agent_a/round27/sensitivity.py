"""Same-chain OOF transfer, excluding all earlier proxy forecasts."""
from time import perf_counter

import numpy as np

from . import alignment as h1, terrain_state as h2, assimilation as h3
from .baseline import DEV, score_mask
from .evaluate import prior_keys, report_file, result, ridge
from .geometry import axes


def run(bank,audit=False):
    tick=perf_counter(); p={}; x,y=axes(bank['C0'].static); w=h1.Warp(x,y); g={k:h2.inputs(bank[k].gfs,bank[k].times,bank[k].static) for k in DEV}
    for k in DEV[1:]:
        keys=prior_keys(k,exact=True); b=bank[k]; train=[bank[j] for j in keys]; a=[]; v=[]
        for j in keys:
            t=bank[j]; m=score_mask(t.times); cl=h1.climate([bank[n] for n in prior_keys(j,exact=True)] or [t]); c=cl[t.hours%24]; field=t.base[...,2:]
            a.append(h1.features(t.gfs,t.hours)[m]); v.append(h1.fit_series(w,(field-c)[m],c[m],t.y[m,...,2:])[:,0])
        X=np.concatenate(a); Y=np.concatenate(v); mu=X.mean(0); sd=X.std(0).clip(.1); Z=np.column_stack((np.ones(len(X)),(X-mu)/sd)); st=dict(mu=mu,sd=sd,beta=ridge(Z,Y,2*len(X)),clim=h1.climate(train))
        p.setdefault('alignment',{})[k]=h1.predict(st,b.gfs,b.hours,b.base,w)[0]
        t,_=h2.fit(bank,g,keys); p.setdefault('regime',{})[k]=h2.forecast(g[k],b,t)[0]
        en,_=h3.encoding(train)
        for d in h3.DIMENSIONS:
            st=h3.fit(train,en,d); pred,_,_=h3.predict(st,b.gfs,b.hours,b.base); p.setdefault(f'filter/{d}',{})[k]=pred
    out={n:result(bank,q,'CAUSAL') for n,q in p.items()}
    return report_file('sensitivity',out,audit,perf_counter()-tick,kind='CAUSAL')
