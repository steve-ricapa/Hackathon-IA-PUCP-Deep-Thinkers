"""Small cloud/alpha response bank: hypothetical scenarios, not inferred weather."""
from time import perf_counter

import numpy as np

from train.agent_a.round33.data import load, CUTS
from train.agent_a.round33.geo import official_mesh
from train.agent_a.round33.run import provenance
from .run import ROOT, write
from .thermal import Engine, hash_array, temps

NAMES=('cloud_clear','cloud_overcast','alpha_half','alpha_double')
CONFIG=(dict(thermal=True,cloud=0.),dict(thermal=True,cloud=1.),dict(stable=True,alpha=.5),dict(stable=True,alpha=2.))


def bank():
    t,x,_,s=load(labels=False); m,z,_=official_mesh(s); h=m.halo(); e=Engine(provenance(s))
    ids=np.flatnonzero((t>=np.datetime64(CUTS[0]))&(t.astype(int)%3==0)); uv=[]; seconds=[]; hits=[]; clock=perf_counter()
    for j,i in enumerate(ids):
        wind=h.gfs(x[i,...,2:],s); temp,*_=temps(x[i],s); ctl,_,_=e.simulate(m,z,wind,t[i],legacy=True)
        a,b,c=zip(*(e.simulate(m,z,wind,t[i],temp=temp,**config) for config in CONFIG))
        ctl=m.wrf(ctl,s).astype(float); uv.append(np.stack([m.wrf(v,s)-ctl for v in a])); seconds.append(b); hits.append(c)
        if j%48==0: print('bank',j+1,len(ids),flush=True)
    p=ROOT/'bank.tmp.npz'; np.savez_compressed(p,time=t[ids],delta=uv,names=NAMES,source=e.source,dem=hash_array(z),exe=e.sha); p.replace(ROOT/'bank.npz')
    report=dict(names=list(NAMES),hours=len(ids),seconds=np.sum(seconds,0).tolist(),hits=np.sum(hits,0).tolist(),wall_seconds=perf_counter()-clock)
    write('bank',report); print(report,flush=True)
