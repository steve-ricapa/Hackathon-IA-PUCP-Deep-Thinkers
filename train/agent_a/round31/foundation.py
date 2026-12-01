"""Offline public tabular pilots with prefix-only bases and matched controls."""
import argparse
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA

from train.agent_a.gpu import gpu_lock
from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import load_prefix, read, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal
from train.agent_a.round28.baseline import baseline
from train.agent_a.round29.evaluate import official, metric
from .pilot import EARLY, ROOT, S, design, episodes, regress, setup, verify_field

WEIGHT = ROOT/'public'/'tabicl-regressor-v2-20260212.ckpt'
DIGEST = '0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'
PFN_WEIGHT = ROOT/'public'/'tabpfn-v2-regressor-v2_default.ckpt'
PFN_DIGEST = '2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736'


def predictor(device, name):
    if name=='tabpfn2':
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(model_path=PFN_WEIGHT, n_estimators=1, device=device,
                               inference_precision=torch.float32, random_state=31, n_jobs=3)
    from tabicl import TabICLRegressor
    return TabICLRegressor(model_path=WEIGHT,allow_auto_download=False,n_estimators=1,
                           device=device,use_amp=False,use_fa3=False,random_state=31,n_jobs=3)


def predict(model, q):
    # Compare against a batch with unrelated synthetic companion rows. If the API
    # uses evaluation-wide statistics, use only singleton queries in production.
    a = model.predict(q[:1])
    b = model.predict(np.r_[q[:1],np.full((2,q.shape[1]),9.)])[:1]
    same = bool(np.allclose(a,b,rtol=2e-5,atol=1e-5))
    if same:
        p = model.predict(q)
        same = bool(np.allclose(a,p[:1],rtol=2e-5,atol=1e-5))
        if same: return p, same
    return np.concatenate([model.predict(r[None]) for r in q]), same


def reduce(x, q, y):
    mu, sd = x.mean(0), x.std(0).clip(.03)
    xp = PCA(n_components=32,svd_solver='randomized',random_state=31).fit((x-mu)/sd)
    yp = PCA(n_components=4,svd_solver='randomized',random_state=31).fit(y)
    return xp.transform((x-mu)/sd),xp.transform((q-mu)/sd),yp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda'); ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--residual',action='store_true',help='Frozen E0→E1 OOF pilot')
    ap.add_argument('--model',choices=['tabicl','tabpfn2'],default='tabicl')
    ap.add_argument('--audit',action='store_true')
    a = ap.parse_args(); model = a.model
    weight,digest = (WEIGHT,DIGEST) if model=='tabicl' else (PFN_WEIGHT,PFN_DIGEST)
    assert sha(weight)==digest
    start=perf_counter(); torch.set_num_threads(3)
    with (gpu_lock() if a.device=='cuda' else nullcontext()):
        if a.device=='cuda': torch.cuda.reset_peak_memory_stats()
        rng=np.random.default_rng(31); x=rng.normal(size=(320,32)); q=rng.normal(size=(8,32))
        smoke=predictor(a.device,model).fit(x,x[:,0]+x[:,1]**2)
        p, independent=predict(smoke,q); assert p.shape==(8,) and np.isfinite(p).all()
        del smoke
        print('Smoke',independent, 'seconds',round(perf_counter()-start,2),'RSS MiB',peak_mib(),
              'CUDA MiB',torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else 0.,flush=True)
        if a.smoke: return
        d=load_prefix(); bank,m=baseline(d); grid=Grid(d.static,9); rows={}
        for k in (('E1',) if a.residual else EARLY):
            tr,va,all_va,h,t0=setup(d,k)
            x,y,q,off,qy,qx=design(d,grid,tr,va,h,absolute=not a.residual)
            if a.residual:
                train=bank['E0']; ix=np.searchsorted(h,train.hours)
                np.testing.assert_array_equal(h[ix],train.hours)
                keep=(train.hours<t0-24)&(train.hours%3==0)
                assert np.isin(ix[keep],tr).all()
                x=x[np.searchsorted(tr,ix[keep])]
                diff=(train.y[keep,...,2:]-train.base[keep,...,2:])/S[2:]
                y=Grid.apply(qy.T,qx.T,grid.parts(diff)[0]).reshape(len(x),-1)
            x,q,yp=reduce(x,q,y); yy=yp.transform(y); pred={}
            b=bank[k].base[va-all_va[0]] if k in bank else off
            cm,fine=grid.parts(b[...,2:]); raw=d.y[va]; base=official(b,raw)
            pred['base']=verify_field(grid,b,raw)
            for name in ('ridge','pls','krr',model):
                tick=perf_counter(); inv=[]; seconds=[]
                if name==model:
                    pp=[]
                    for z in yy.T:
                        t=perf_counter(); v, flag=predict(predictor(a.device,model).fit(x,z),q); pp.append(v); inv.append(flag); seconds.append(perf_counter()-t)
                    z=np.column_stack(pp)
                else: z=regress(name,x,yy,q)
                field=Grid.apply(qy,qx,yp.inverse_transform(z).reshape(len(va),*grid.shape,2))*S[2:]
                for label,w in (('replacement',1.),('blend',.25)):
                    p=b.copy(); p[...,2:]=b[...,2:]+field*w if a.residual else fine+cm*(1-w)+field*w
                    row=verify_field(grid,p,raw); sse=np.asarray(row['sse'])
                    row['episodes']={str(w):episodes(sse,base,h[va],t0,w) for w in (24,72,168)}
                    pred[f'{name}-{label}']=row
                pred[name]=dict(seconds=perf_counter()-tick,independent=inv,coefficient_seconds=seconds)
            rows[k]=pred; print(k,{n:round(metric(np.asarray(r['sse']))['score'],6) for n,r in pred.items() if 'sse' in r},flush=True)
        keys=[k for k in EARLY[1:] if k in rows]
        panel={n:metric(np.concatenate([rows[k][n]['sse'] for k in keys])) for n,r in rows[keys[0]].items() if 'sse' in r}
        path=ROOT/(f'{model}-oof.json' if a.residual else f'{model}.json')
        doc=dict(rows=rows,panel=panel,checkpoint=digest,seed=31,device=a.device,r28=m['prefix_sha256'])
        if a.audit:
            old=read(path)
            for k,r in rows.items():
                for name in ('ridge','pls','krr',model):
                    for field in ('seconds','coefficient_seconds'):
                        r[name].pop(field); old['rows'][k][name].pop(field)
            numeric_equal(doc,{k:old[k] for k in doc})
        else:
            write(path,dict(**doc,seconds=perf_counter()-start,rss_mib=peak_mib(),
                            cuda_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else 0))
        print({n:round(r['score'],6) for n,r in panel.items()},flush=True)


if __name__=='__main__':
    main()
