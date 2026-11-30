"""Shared scoring, audit and train-only artifact utilities."""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .baseline import CONTROL, CUTS, DEV, ROOT, S, bank_stats, compare, read, score_mask, sha, stats, write

SEED = 27


def provenance(kind):
    assert kind in ('CAUSAL','ORACLE','CONTROL')
    paths=[*Path(__file__).parent.glob('*.py'),Path(__file__).with_name('PLAN.md')]
    return dict(kind=kind,uses_eval_wrf=kind=='ORACLE',eligible_for_promotion=False,
                control=CONTROL,seed=SEED,utc=datetime.now(timezone.utc).isoformat(),
                git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                code={p.name:sha(p) for p in sorted(paths)}, compute='CPU')


def result(bank, fields, kind, uses_future_gfs=False):
    assert kind in ('CAUSAL','ORACLE','CONTROL') and (not uses_future_gfs or kind!='CAUSAL')
    control=bank_stats(bank,fields); scored={}; episodes={str(n):[] for n in (24,48,72)}; ss=np.zeros(4); ns=0
    for k,p in fields.items():
        b=bank[k]; assert p.shape==b.y.shape and np.isfinite(p).all()
        scored[k]=stats(p,b.fold); m=score_mask(b.times); q=p[m].copy(); q[...,0]=q[...,0].clip(0,100)
        a=np.square(q-b.y[m],dtype='float64').sum((1,2)); z=np.square(b.base[m]-b.y[m],dtype='float64').sum((1,2)); ss+=(z-a).sum(0); ns+=len(a)
        for n in episodes:
            group=(b.hours[m]-int(b.times[0].normalize().timestamp()/3600))//int(n)
            for v in np.unique(group):
                j=group==v; gain=((np.sqrt(z[j].mean(0))-np.sqrt(a[j].mean(0)))/S).mean()/np.sqrt(2450)
                episodes[n].append(float(gain))
    r=compare(scored,control)
    return dict(kind=kind,uses_eval_wrf=kind=='ORACLE',uses_future_gfs=uses_future_gfs,eligible_for_promotion=False,**r,
                delta_sse=ss.tolist(), scored_hours=ns, episode={n:dict(n=len(x),wins=sum(v>0 for v in x),min=min(x),delta=x) for n,x in episodes.items()})


def prior_keys(k, exact=False):
    keys=list(CUTS)[:list(CUTS).index(k)]
    return tuple(n for n in keys if not exact or n in DEV)


def training(bank,k,keys=None):
    keys=prior_keys(k) if keys is None else keys
    if not keys or not all(bank[n].times[-1]<bank[k].times[0] for n in keys):
        raise ValueError('Training requires earlier OOF')
    return [bank[n] for n in keys]


def ridge(x,y,lam):
    return solve(x.T@x+lam*np.eye(x.shape[1]), x.T@y, assume_a='pos')


def combine(bank, predictions, rows):
    from scipy.optimize import minimize
    for name in predictions:
        row=rows[name]
        if row['kind']!='CAUSAL' or row['uses_eval_wrf'] or row.get('uses_future_gfs'):
            raise ValueError('Oracle or control cannot be combined into a predictor')
    names=list(predictions); base={}; weights={}; correlations={}; overlaps={}
    for k in CUTS:
        c=bank[k]; available=[j for j in prior_keys(k) if all(j in predictions[n] for n in names)]
        if not available or not all(k in predictions[n] for n in names): continue
        a=np.zeros((len(names),len(names))); b=np.zeros(len(names)); nobs=0
        for j in available:
            p=bank[j]; m=score_mask(p.times)
            v=np.stack([((predictions[n][j][m]-p.base[m])/S).ravel() for n in names]); e=((p.y[m]-p.base[m])/S).ravel()
            a+=v@v.T; b+=v@e; nobs+=len(e)
        G=a/nobs; h=b/nobs; w=minimize(lambda w:w@G@w-2*h@w,np.zeros(len(names)),jac=lambda w:2*(G@w-h),
              bounds=[(0,1)]*len(names),constraints=[{'type':'ineq','fun':lambda w:1-w.sum()}],method='SLSQP', options={'ftol':1e-13}).x
        if np.any(w < -1e-9) or w.sum()>1+1e-9: raise ValueError('Invalid blend')
        base[k]=c.base+sum(w[i]*(predictions[n][k]-c.base) for i,n in enumerate(names)); weights[k]=dict(prior=available,w=w.tolist())
        correlations[k]=(G/np.sqrt(np.outer(np.diag(G),np.diag(G))).clip(1e-15)).tolist()
        overlaps[k]=dict(individual_normalized_sse_gain=(2*h-np.diag(G)).tolist(),cross=G.tolist())
    return base,dict(order=names,weights=weights,correction_cosine_oof=correlations,overlap_oof=overlaps)


def save_model(path,state,audit):
    """Every invocation checks existing numerical state or stores then reloads it."""
    if not audit:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**state)
        path.with_suffix('.tmp').replace(path)
    with np.load(path,allow_pickle=False) as z: out=dict(z)
    assert out.keys()==state.keys()
    for k in state:
        np.testing.assert_allclose(out[k],state[k],rtol=1e-7,atol=1e-8)
    return out,dict(path=path.name,sha256=sha(path),mib=path.stat().st_size/2**20,
                    kind='CAUSAL',uses_eval_wrf=False,eligible_for_promotion=False)


def numeric_equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: numeric_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): numeric_equal(x,y)
    elif isinstance(a,(float,np.floating)): np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
    else: assert a==b,(a,b)


def report_file(name,payload,audit,seconds,kind='ORACLE',figures=(),extras=None):
    path=ROOT/f'{name}.json'; clean=json.loads(json.dumps(payload,allow_nan=False))
    if audit:
        old=read(path); numeric_equal(clean,old['results']); assert old['control_sha256']==sha(ROOT/'control.npz')
        for f,h in old.get('figures',{}).items(): assert sha(ROOT/f)==h
    else:
        from .cost import peak_mib
        write(path,dict(**provenance(kind),results=clean,seconds=seconds,peak_rss_mib=peak_mib(),
                        command=f'python -B -m train.agent_a.round27.run {name}',control_sha256=sha(ROOT/'control.npz'),
                        figures={f:sha(ROOT/f) for f in figures},**(extras or {})))
    return clean


def main():
    from .run import main as run
    run()


if __name__=='__main__': main()
