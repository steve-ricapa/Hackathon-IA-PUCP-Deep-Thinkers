"""Chronos-2-Synth auxiliary forecasts from historical GFS only."""
from time import perf_counter

import numpy as np
import torch

from train.agent_a.gpu import gpu_lock
from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import NS, load_prefix, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round28.baseline import baseline
from train.agent_a.round29.evaluate import official, metric
from train.agent_a.round30.causal import neighbors
from .pilot import EARLY, ROOT, S, design, episodes, regress, setup, verify_field

WEIGHT = ROOT/'public'/'chronos'
HASH = '920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e'
CONFIG = '01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37'
NAMES = ('plain','linear','chronos')


def inputs(d, stop):
    from train.shared.geo import bilinear
    x = bilinear(d.x[:stop],d.static)
    regions = [b.mean((1,2)) for a in np.array_split(x,2,axis=1) for b in np.array_split(a,2,axis=2)]
    t = d.times.asi8[:stop]//NS
    ids = neighbors(t,tuple(range(-23,1)))
    p = np.column_stack(regions)
    windows = np.where(ids[...,None]>=0,p[ids.clip(0)],np.nan)
    return windows.transpose(0,2,1).copy()


def linear_aux(w):
    current = w[:,:,-1:]
    recent = np.nanmean(w[:,:,-6:],axis=-1,keepdims=True)
    long = np.nanmean(w,axis=-1,keepdims=True)
    return (current+(recent-long)*np.arange(1,4)/9).reshape(len(w),-1)


def predict(model,w):
    p = model.predict(torch.from_numpy(w),prediction_length=3,batch_size=256,cross_learning=False)
    return torch.stack(p)[:,:,int(np.argmin(np.abs(np.asarray(model.quantiles)-.5))),:].numpy().reshape(len(w),-1)


def main():
    from chronos import Chronos2Pipeline
    assert sha(WEIGHT/'model.safetensors')==HASH and sha(WEIGHT/'config.json')==CONFIG
    torch.set_num_threads(3); tick=perf_counter()
    with gpu_lock():
        torch.cuda.reset_peak_memory_stats()
        model=Chronos2Pipeline.from_pretrained(WEIGHT,device_map='cuda',local_files_only=True)
        w=np.random.default_rng(31).standard_normal((4,16,24),dtype='float32')
        p=predict(model,w); assert p.shape==(4,48) and np.isfinite(p).all()
        np.testing.assert_allclose(p[:1],predict(model,w[:1]),rtol=2e-5,atol=1e-5)
        print('Chronos smoke',round(perf_counter()-tick,2),peak_mib(),torch.cuda.max_memory_allocated()/2**20,flush=True)
        d=load_prefix(); grid=Grid(d.static,9); bank,m=baseline(d)
        stop=setup(d,'E1')[2][-1]+1
        w=inputs(d,stop); lin=linear_aux(w); stage=perf_counter()
        aux=np.concatenate([predict(model,z) for z in np.array_split(w,np.arange(128,len(w),128))]); assert np.isfinite(aux).all()
        aux_seconds=perf_counter()-stage
        print('Chronos auxiliary seconds',round(aux_seconds,2),flush=True)
    rows={}
    for k in EARLY:
        tr,va,v,h,t0=setup(d,k); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        b=bank[k].base[va-v[0]] if k in bank else off
        raw=d.y[va]; base=official(b,raw); pred={'base':verify_field(grid,b,raw)}
        for name,e in zip(NAMES,(np.empty((stop,0)),lin,aux)):
            z=regress('ridge',np.c_[x,e[tr]],y,np.c_[q,e[va]])
            delta=Grid.apply(qy,qx,z.reshape(len(va),*grid.shape,2))*S[2:]
            p=off.copy(); p[...,2:] += delta
            qv=b.copy(); qv[...,2:] += .25*grid.parts(p[...,2:]-b[...,2:])[0]
            for label,a in (('plain',p),('blend',qv)):
                row=verify_field(grid,a,raw); sse=np.asarray(row['sse'])
                row['episodes']={str(w):episodes(sse,base,h[va],t0,w) for w in (24,72,168)}
                pred[f'{name}-{label}']=row
        rows[k]=pred; print(k,{n:round(metric(np.asarray(r['sse']))['score'],6) for n,r in pred.items()},flush=True)
    panel={n:metric(np.concatenate([rows[k][n]['sse'] for k in EARLY[1:]])) for n in rows['E0']}
    write(ROOT/'chronos.json',dict(rows=rows,panel=panel,checkpoint=HASH,config=CONFIG,aux_seconds=aux_seconds,
                                 r28=m['prefix_sha256'],seconds=perf_counter()-tick,rss_mib=peak_mib(),
                                 cuda_mib=torch.cuda.max_memory_allocated()/2**20))
    print({n:round(r['score'],6) for n,r in panel.items()},flush=True)


if __name__=='__main__':
    main()
