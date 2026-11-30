"""Forward R3–R9 reconstruction and cached, dependency-aware R10–R17 assembly."""
import argparse
import importlib.util
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from train.agent_a.round6.competitive import local_design, residual_fit, residual_predict
from train.agent_a.round6.integrate import WORKTREE, checked, fold
from train.agent_a.round8.eval import load, mix, pool
from train.agent_a.round8.protocol import read, sha, write
from train.agent_a.round9.data import spacing, smooth
from train.agent_a.round10.run import ROOT as R10, average, job, key
from train.agent_a.round10.freeze_vapor import overlay
from train.agent_a.round12.run import baseline as r10_replay
from train.agent_a.round18.run import reference as r17_replay
from train.agent_a.round26.r3 import replay, recipe
from train.agent_a.round27.baseline import CUTS, DEV, EvalBatch, array_hash, bank_stats, load_prefix
from train.agent_a.round27.evaluate import numeric_equal, provenance, result
from train.shared.data import split_indices
from train.shared.metrics import OFFICIAL_SCALE, score_mask
from train.shared.preprocess import temporal_windows

ROOT=R10.with_name('round28'); R7=R10.with_name('round7')/'agent_b'; KEYS=tuple(CUTS)[1:]
CONTROL='R28_CACHED_FORWARD'
SPECS={'linear':('linear',(0,),True),'rbf':('rbf',(0,),True),'clock':('clock',(0,),True),
       'clock-lags':('clock',(2,1,0),True),'mos-linear':'linear','mos-nonlinear':'nonlinear'}


def legacy_models():
    path=WORKTREE.parents[1]/'train/agent_b/round7/models.py'
    spec=importlib.util.spec_from_file_location('r28_legacy_round7_cpu',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m,path


def r7_selector(d,k,tr,va):
    m,path=legacy_models(); fit_end=pd.Timestamp(CUTS[k][0],tz='UTC')-pd.Timedelta(days=7)
    a,b=tr[d.times[tr]<fit_end],tr[d.times[tr]>=fit_end]; assert len(a) and len(b) and a[-1]<b[0]<va[0]
    fields=m.mos_fields(SimpleNamespace(x=d.x[:va[-1]+1].copy(),times=d.times[:va[-1]+1],static=d.static),va[-1]+1); mask=score_mask(d.times[b]); y=d.y[b][mask]
    for name,s in SPECS.items():
        if name.startswith('mos'): fn=lambda i,j,g:m.mos(d,i,j,s,g,fields); grid=(.025,.15)
        else: fn=lambda i,j,g:m.krr(d,i,j,s,g); grid=tuple((w,l) for w in ((1.,) if name=='linear' else (.45,1.6)) for l in (.05,1.))
        # Legacy R7 scores its raw candidates (no RH clipping before selecting).
        scores=[(g,float(1-np.mean(np.sqrt(np.square(p[mask]-y,dtype='float64').mean((0,1,2)))/OFFICIAL_SCALE))) for g,p,_ in fn(a,b,grid)]
        best=max(scores,key=lambda row:row[1])[0]
        yield name,best,scores,fn


def fit_r7(d,k,tr,va):
    _,path=legacy_models(); fit_end=pd.Timestamp(CUTS[k][0],tz='UTC')-pd.Timedelta(days=7)
    out={}; meta={}; directory=ROOT/'r7'/k; directory.mkdir(parents=True,exist_ok=True)
    journal=directory/'models.json'
    if journal.exists():
        doc=read(journal); assert doc['legacy_sha256']==sha(path) and doc['prefix']==[str(d.times[tr[0]]),str(d.times[tr[-1]])]
        for n,row in doc['models'].items():
            f=directory/f'{n}.npz'; assert sha(f)==row['forecast_sha256'] and sha(directory/f'{n}.pt')==row['state_sha256']
            with np.load(f,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['time'],d.times[va].asi8); out[n]=z['pred']
        return out,doc
    for name,best,loss,fn in r7_selector(d,k,tr,va):
        _,p,state=next(fn(tr,va,(best,))); out[name]=p
        dest=directory/f'{name}.npz'; np.savez_compressed(dest,time=d.times[va].asi8,pred=p); ck=directory/f'{name}.pt'; torch.save(state,ck)
        meta[name]=dict(choice=best,validation=loss,state_sha256=sha(ck),forecast_sha256=sha(dest)); print('R7',k,name,flush=True)
    doc=dict(models=meta,legacy_sha256=sha(path),prefix=[str(d.times[tr[0]]),str(d.times[tr[-1]])],inner_start=fit_end.isoformat())
    write(journal,doc); return out,doc


def cached_r7(k,f):
    out={}; meta={}
    for n in SPECS:
        folder=R7/'runs'/n/k; row=read(folder/'summary.json'); p=folder/Path(row['prediction']['path']).name; ck=folder/Path(row['checkpoint']['path']).name
        assert sha(p)==row['prediction']['sha256'] and sha(ck)==row['checkpoint']['sha256']
        out[n]=checked([p],f)[0]; meta[n]=dict(summary_sha256=sha(folder/'summary.json'),forecast_sha256=sha(p),state_sha256=sha(ck),selection=row['selection'])
    return out,dict(models=meta)


def neural(k,f,prefix_hours):
    state=read(R10/'research_state.json')['completed']; records={}; out=[]
    for name in ('a1','branch'):
        ps=[]; records[name]=[]
        for seed in range(3):
            if k not in DEV:
                row=state[key(job(name,'tail',21,k,seed))]; assert tuple(row['bounds'])==f[-1] and row['train_hours']==prefix_hours
                entry=row['variants']['e21']; pred=entry['prediction']
            elif name=='a1':
                row=read(R10.with_name('round8')/'agent_a/state.json')['completed'][f'A1/{seed}/{k}']; assert row['train_end_exclusive']==f[-1][0] and row['seed']==seed
                assert row['checkpoint_epoch']==21 and row['onecycle_epochs']==25 and row['spec']['ridge']==0
                entry=row['variants']['main']; pred=entry['prediction'] if 'prediction' in entry else entry['prediction.npz']
            else:
                row=read(R10.with_name('round9')/f'runs/branch/{seed}/{k}/summary.json'); assert tuple(row['bounds'])==f[-1] and row['train_hours']==prefix_hours
                entry=row['files']; pred=entry['prediction.npz']
            for v in entry.values(): assert sha(Path(v['path']))==v['sha256']
            ps.append(load(pred,f)); records[name].append(entry)
        out.append(average(ps))
    return out,records


def read_field(artifact,f,key):
    p=Path(artifact['path']); assert sha(p)==artifact['sha256']
    with np.load(p,allow_pickle=False) as z:
        if 'times' in z: np.testing.assert_array_equal(z['times'],f[0].strftime('%Y%m%d%H'))
        if 'time' in z: np.testing.assert_array_equal(z['time'],f[0].asi8)
        return z[key]


def r10_anchor(k,nine,f,dist):
    """Thermo-PC RH is anchored to R9 RH and uses the corrected T, not old R9 T."""
    def source(name):
        root=R10/'analog'/(name+('-earlier' if k not in DEV else '')); row=read(root/f'{k}.json')
        assert tuple(row['bounds'])==f[-1]; r=row['artifact']; return read_field(r,f,'prediction'),r
    wind,wr=source('windmetric'); clock,cr=source('clock'); root=R10/'local_analog'; row=read(root/f'hybrid-{k}.json'); assert tuple(row['bounds'])==f[-1]
    ar=row['artifact']; hy=read_field(ar,f,'uv'); q=mix(nine,wind,.25,(2,3)); q[...,2:]+=.25*(hy-wind[...,2:]); t=clock[...,1:2]-q[...,1:2]; q[...,1:2]+=.25*(t-smooth(t,dist,15))
    r=read(R10/'moisture_specialist'/('development.json' if k in DEV else 'earlier.json'))['artifacts']['thermo-pc'][k]; vapor=read_field(r,f,'prediction')[...,0]
    return overlay(q,vapor),dict(wind=wr,clock=cr,wind_hybrid=ar,thermo_pc=r)


def upper(c,k,nine,old_nine):
    """Assemble separately verified prefix outputs on the new R9, not on the old proxy."""
    from .cascade import r10
    from train.agent_a.round12.run import ROOT as R12
    from train.agent_a.round14.freeze import load_delta
    from train.agent_a.round18.run import ROOT as R18
    f=c.folds[k]; dist=c.c.dist; new,records=r10_anchor(k,nine,f,dist); old,_=r10_anchor(k,old_nine,f,dist)
    if k in DEV:
        row=read(R10/'champions/r10-hybrid-thermopc-local-t/FROZEN.json')['predictions'][k]
        np.testing.assert_allclose(old,load(row,f),rtol=2e-7,atol=4e-5)
    p10,record=r10(k,new,f,dist); old10,_=r10(k,old,f,dist); records['r10']=record
    np.testing.assert_allclose(old10,r10_replay(c,k),rtol=2e-7,atol=7e-5)
    # Apply the prefix-local spatial deltas explicitly, never using the old merged answer as input.
    row=read(R12/'champions/r12-local-trajectories/FROZEN.json')['inputs'][k]; twelve=np.concatenate([read_field(a['artifact'],f,'delta') for a in row],-1)
    four,rm=load_delta(c,k,'terrain','slope'); ref=read(R18/'r17.json'); mp=ref['path']; assert sha(Path(mp))==ref['sha256']; src=read(Path(mp))['inputs'][k]
    assert sha(Path(src[0]['path']))==src[0]['sha256']; seventeen=read_field(src[1],f,'privileged')
    def apply_late(p):
        p=p+twelve; q=p.copy(); q[...,2:]+=four; r=q.copy(); r[...,2:]+=seventeen
        return p,q,r
    p12,p14,p17=apply_late(p10); np.testing.assert_allclose(apply_late(old10)[-1],r17_replay(c,k),rtol=2e-7,atol=7e-5)
    records.update(r12=row,r14=rm,r17=src)
    return p10,p12,p14,p17,records


def build(d):
    from train.agent_a.round26.r3 import ROOT as R26
    torch.set_num_threads(2); started=perf_counter(); seq=replay(d,recipe()[0]); folds={k:fold(d,b) for k,b in CUTS.items()}
    c=SimpleNamespace(folds=folds,c=SimpleNamespace(d=d,dist=spacing(d.static)),state=read(R10/'research_state.json'))
    w,_=temporal_windows(d.x,d.times); h=d.times.hour.to_numpy(); prior=[]; scores={}; bank={}; manifest={}; histories={}; stage={n:{} for n in ('r3','r4','r7','r8','r9','r10','r12','r14','r17')}
    for k,bounds in CUTS.items():
        f=folds[k]; tr,va=split_indices(d.times,*bounds); base=seq[k]['field']; q=base.copy(); assert seq[k]['source']==[p for p,_ in prior]
        p4=ROOT/'r4'/f'{k}.npz'; p4.parent.mkdir(parents=True,exist_ok=True)
        if prior:
            j=np.concatenate([a for _,a in prior]); assert d.times[j[-1]]<d.times[va[0]]
            s=residual_fit(local_design(w[j],h[j],d.static),np.concatenate([d.y[a,...,2:]-seq[n]['field'][...,2:] for n,a in prior])); q[...,2:]+=.25*residual_predict(w[va],h[va],d.static,s)
            state={name:np.concatenate([part[name] for part in s]) for name in s[0]}
        else: state={}
        if not p4.exists(): np.savez_compressed(p4,**state,prior_time=d.times[np.concatenate([a for _,a in prior])].asi8 if prior else np.empty(0,dtype='int64'))
        with np.load(p4,allow_pickle=False) as z:
            for name,v in state.items(): np.testing.assert_allclose(z[name],v,rtol=1e-8,atol=1e-9)
        names=['reference',*SPECS]; chosen=tuple(min(names,key=lambda n:sum(scores[jj][n][ch] for jj,_ in prior)) for ch in range(4)); wind=q.copy()
        pp,rs=cached_r7(k,f) if k in DEV else fit_r7(d,k,tr,va)
        m=score_mask(f[0]); scores[k]={n:np.square(p[m]-f[1][m],dtype='float64').sum((0,1,2)) for n,p in {'reference':q,**pp}.items()}; prior.append((k,va))
        for ch,n in enumerate(chosen):
            if n!='reference': wind[...,ch]=q[...,ch]+.25*(pp[n][...,ch]-q[...,ch])
        manifest[k]=dict(train=[str(d.times[tr[0]]),str(d.times[tr[-1]])],hours=len(tr),r3_raw_sha256=sha(R26/'r3'/k/'raw.json'),r4_state_sha256=sha(p4),r7=rs,r7_prior=seq[k]['source'],r7_selected=chosen)
        if k=='P0': continue  # startup OOF for R3/R4/R7, not a partial target for RRR
        (a1,br),neural_records=neural(k,f,len(tr)); eight=mix(q,a1,.5,(0,1,2,3)); eight[...,3]+=.25*(wind[...,3]-q[...,3]); nine=mix(eight,br,.25,(2,3))
        if k in DEV:
            q4=checked([WORKTREE/f'round4/agent_b/runs/oof-0.25/{k}/predictions.npz'],f)[0]
            # Historical branch path, reconstructed from its actual A1 archive/gate.
            gate=read(R7/'runs/channel-oof'/k/'summary.json'); gpath=R7/'runs/channel-oof'/k/Path(gate['prediction']['path']).name; assert sha(gpath)==gate['prediction']['sha256']
            oldwind=checked([gpath],f)[0]; old8=mix(q4,a1,.5,(0,1,2,3)); old8[...,3]+=.25*(oldwind[...,3]-q4[...,3]); old=mix(old8,br,.25,(2,3)); histories[k]=r17_replay(c,k)
        else: old=mix(a1,br,.25,(2,3))
        ten,twelve,fourteen,last,records=upper(c,k,nine,old); last[...,0]=last[...,0].clip(0,100)
        manifest[k].update(neural=neural_records,r10_anchors=records)
        bank[k]=EvalBatch(f[0],f[1],last,d.x[va],d.static,bounds)
        for n,p in zip(stage,(base,q,wind,eight,nine,ten,twelve,fourteen,last)): stage[n][k]=p
        print('chain',k,chosen,pool(bank_stats(bank,[k])[k])['official'],flush=True)
    if histories:
        h=result(bank,histories,'CONTROL'); np.testing.assert_allclose(h['pooled']['official'],.4957466450488901,atol=1e-10)
    return bank,stage,manifest,perf_counter()-started


def path_for(k): return ROOT/'base'/f'{k}.npz'


def baseline(d,audit=False,generate=False):
    p=ROOT/'base.json'; prefix=array_hash(d.times.asi8,d.x,d.y,*(d.static[k] for k in sorted(d.static))); out={}
    if generate or audit:
        out,stages,src,dt=build(d)
        if generate:
            files={}
            for k,b in out.items():
                f=path_for(k); f.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(f,time=b.times.asi8,**{n:x[k] for n,x in stages.items()}); files[k]=sha(f)
            base={k:out[k].base for k in DEV}
            write(p,dict(**{**provenance('CONTROL'),'control':CONTROL},prefix_sha256=prefix,files=files,source=src,seconds=dt,
                         metrics={n:result(out,{k:z[k] for k in DEV},'CONTROL') for n,z in stages.items()}))
    m=read(p); assert m['prefix_sha256']==prefix
    for k in KEYS:
        f=path_for(k); assert sha(f)==m['files'][k]; t=d.times; _,ix=split_indices(t,*CUTS[k])
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['time'],t[ix].asi8)
            if k in out:
                for n,v in stages.items(): np.testing.assert_allclose(v[k],z[n],atol=2e-8,rtol=1e-8)
            out[k]=EvalBatch(t[ix],d.y[ix],z['r17'],d.x[ix],d.static,CUTS[k])
    assert m['control']==CONTROL
    q=result(out,{k:out[k].base for k in DEV},'CONTROL'); numeric_equal(q,m['metrics']['r17']); print('R28 baseline',q['pooled'],flush=True)
    return out,m


def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',action='store_true'); a=p.parse_args(); baseline(load_prefix(),audit=a.audit,generate=not a.audit)


if __name__=='__main__': main()
