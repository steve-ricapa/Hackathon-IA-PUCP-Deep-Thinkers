"""Refit the original R7-B candidates into an isolated private directory."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from train.agent_a.round27.baseline import CUTS, DEV, load_prefix, read, sha, write
from train.agent_a.round28 import baseline as r28
from train.shared.data import split_indices
from train.shared.preprocess import temporal_windows

ROOT = Path('.private/experiments/round31')


def infer_r7(legacy, x, times, static, ids, state):
    """Use only GFS/context plus fitted state; no dataset or WRF argument."""
    stop = ids[-1]+1
    x,times = x[:stop],times[:stop]
    hour = times.hour.to_numpy(); h = hour[ids]
    c = state['climate'].numpy()
    if 'dual' in state:
        kind,lags,anom = state['spec']
        z = (x-state['gfs_climate'].numpy()[hour]) if anom else x
        w,m = temporal_windows(z/state['scale'].numpy(),times,lags)
        a = torch.from_numpy(w.reshape(stop,-1)); a /= a.shape[1]**.5
        a = torch.cat([a,torch.from_numpy(m.astype('float32'))*.10],1)
        t = torch.from_numpy((h*np.pi/12).astype('float32')); g = torch.stack((t.sin(),t.cos()),1)
        q = legacy.kernel(a[ids],state['anchors'],g,state['hours'],kind,state['params'][0])
        dual = state['dual']
        p = torch.cat([q@dual[:,j:j+320] for j in range(0,dual.shape[1],320)],1).numpy()
        return p.reshape(len(ids),*c.shape[1:])+c[h]
    (local,near,old),missing = legacy.mos_fields(SimpleNamespace(x=x.copy(),times=times,static=static),stop)
    gc = state['gfs_climate'].numpy(); nc = state['neighbor_climate'].numpy(); ref=c[h]
    step=local[ids]-old[ids]; step[missing[ids]]=0
    a,b=local[ids]-gc[h],near[ids]-nc[h]
    angle=h[:,None,None]*np.pi/12
    cyc=np.broadcast_to(np.concatenate([np.sin(angle),np.cos(angle)],2),(*a.shape[:2],2))
    inputs=[a,b,step,ref,cyc]
    if state['spec']=='nonlinear':
        inputs.extend([a*np.abs(a),a*cyc[...,:1],a*cyc[...,1:],a*ref,
                       np.hypot(local[ids,:,2],local[ids,:,3])[...,None]])
    z=np.concatenate(inputs,axis=2).astype('float32')
    parts=[]
    for j,ch in enumerate(state['chunks']):
        sl=slice(j*80,(j+1)*80)
        v=torch.from_numpy(z[:,sl]).transpose(0,1).contiguous()
        p=((v-ch['mean'])/ch['sd'])@ch['beta']+ch['bias']
        parts.append(p.transpose(0,1).numpy()+ref[:,sl])
    return np.concatenate(parts,axis=1).reshape(len(ids),*static['dem'].shape,4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--reload', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    tick = perf_counter()
    d = load_prefix()
    ref = ROOT/('r7-reload.json' if args.reload else 'r7-refit.json')
    legacy,src = r28.legacy_models()
    rows = {}
    for k in DEV:
        tr, va = split_indices(d.times, *CUTS[k])
        historical, meta = r28.cached_r7(k, r28.fold(d, CUTS[k]))
        if args.audit and not (ROOT/'r7'/k/'models.json').is_file():
            raise FileNotFoundError(k)
        old_root = r28.ROOT
        try:
            r28.ROOT = ROOT
            predictions, fresh = r28.fit_r7(d, k, tr, va)
        finally:
            r28.ROOT = old_root
        rows[k] = {name: dict(max_abs=float(np.max(np.abs(p-historical[name]))),
                              fit_choice=fresh['models'][name]['choice'],
                              archived_choice=meta['models'][name]['selection'])
                   for name, p in predictions.items()}
        if args.reload:
            for name,p in predictions.items():
                state = torch.load(ROOT/'r7'/k/f'{name}.pt',map_location='cpu',weights_only=True)
                q = infer_r7(legacy,d.x,d.times,d.static,va,state)
                np.testing.assert_allclose(q,p,atol=3e-5,rtol=1e-6)
                rows[k][name]['reload_max_abs']=float(np.max(np.abs(q-p)))
            print(k,'reload error',max(v['reload_max_abs'] for v in rows[k].values()),flush=True)
        print(k, 'max abs', max(v['max_abs'] for v in rows[k].values()), flush=True)
    summary = dict(legacy_sha=sha(src), cuts=rows)
    if args.audit:
        assert summary == read(ref)
    else:
        write(ref, summary)
    print('R7 verification seconds', round(perf_counter()-tick, 2), flush=True)


if __name__ == '__main__':
    main()
