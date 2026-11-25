"""Frozen R4/R5 replay and second submission builder (never uploads)."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from train.agent_a.round3 import submit_final as r3submit
from train.shared.data import load_dataset, split_indices
from train.shared.geo import bilinear
from train.shared.metrics import score_mask
from train.shared.preprocess import Normalizer, temporal_windows
from .integrate import A, DEV, WORKTREE, blocks, checked, contract, fold, historic, measure, read, write

OUT=Path('.private/submissions/round5-v2')
WEIGHT_R4=.25
WEIGHT_R5=.2


def dct(x, k, shape=None):
    dims=shape or x.shape[-3:-1]
    def cosine(n,m):
        a=np.cos(np.pi/n*np.arange(m)[:,None]*(np.arange(n)+.5))*np.sqrt(2/n)
        a[0]/=np.sqrt(2); return torch.tensor(a,dtype=torch.float32)
    a,b=(cosine(n,m) for n,m in zip(dims,k))
    if shape: a,b=a.T,b.T
    return (a@torch.from_numpy(np.ascontiguousarray(x)).movedim(-1,-3)@b.T).movedim(-3,-1).numpy()


def spectral_design(w,m,h,n):
    x=dct(n.inputs(w),(8,8)).reshape(len(w),-1)
    phase=h*np.pi/12
    return torch.from_numpy(np.column_stack((x,m,np.sin(phase),np.cos(phase))).astype('float32'))


def spectral_fit(d,ix,w,m,h):
    n=Normalizer.fit(d.x[ix],d.y[ix],h); x=spectral_design(w,m,h,n)
    mu=x.mean(0); sd=x.std(0,unbiased=False).clamp_min(1e-4); a=(x-mu)/sd
    y=torch.from_numpy(dct(n.targets(d.y[ix],h),(24,16)).reshape(len(ix),-1)); o=y.mean(0)
    g=a.T@a; g.diagonal().add_(.40*len(ix)); c=torch.cholesky_solve(a.T@(y-o),torch.linalg.cholesky(g))
    return n,dict(coef=c,intercept=o,mean=mu,sd=sd)


def spectral_predict(n,s,w,m,h):
    x=(spectral_design(w,m,h,n)-s['mean'])/s['sd']
    low=(x@s['coef']+s['intercept']).numpy().reshape(len(h),24,16,4)
    return dct(low,(24,16),(70,35))*n.anom_sd+n.clim[h]


def replay_r5(base,spectral):
    out=base.copy(); out[...,2:]+=WEIGHT_R5*(spectral[...,2:]-base[...,2:]); return out


def verify(d,cuts):
    r5=WORKTREE/'round5/agent_b'; doc=read(r5/'best_config.json'); state=read(r5/'research_state.json')
    source=state['experiments']['spectral-06-0.2']; digest=r3submit.digest
    assert doc['name']=='ensemble-05-1' and doc['result']['spec']=={'fixed':'spectral-06-0.2'} and doc['result']['weight']==1
    assert source['spec']==dict(transform='dct',k=8,output=[24,16],ridge=.40,lags=[2,1,0],quadratic=False) and source['weight']==WEIGHT_R5
    w,m=temporal_windows(d.x,d.times); h=d.times.hour.to_numpy(dtype=np.int64)
    result={}; predictions=None
    for c in (*DEV,'C3'):
        f=fold(d,cuts[c]); tr,va=split_indices(d.times,*cuts[c]); hist=historic(c,f); base=hist['R4']
        if c!='C3':
            rec=source['cuts'][c]['checkpoint']; saved=r5/rec['path']; assert digest(saved)==rec['sha256']
            st=torch.load(saved,weights_only=True); n=Normalizer.fit(d.x[tr],d.y[tr],h[tr]); s=dict(st,sd=st['sd'])
        else: n,s=spectral_fit(d,tr,w[tr],m[tr],h[tr])
        pred=replay_r5(base,spectral_predict(n,s,w[va],m[va],h[va]))
        if c!='C3':
            record=doc['result']['cuts'][c]['prediction']; old=r5/record['path']; assert digest(old)==record['sha256']
            np.testing.assert_allclose(pred,checked([old],f)[0],rtol=1e-6,atol=2e-6)
        result[c]=dict(R3=measure(hist['R3'],f),R4=measure(base,f),R5=measure(pred,f),blocks=blocks(pred,base,f))
        print(c,{k:v['official'] for k,v in result[c].items() if k!='blocks'},flush=True)
        if c=='C3': predictions=(f,pred)
    c3=result['C3']; weekly=c3['blocks']['7']; stable=all(x['delta']>=0 for x in weekly)
    choice='R5' if stable and all(x['R5']['official']>=x['R4']['official'] for x in result.values()) else 'R4'
    write(OUT/'selection.json',dict(chosen=choice,scores=result,rule='R5 only if every cut and C3 weekly blocks improve or tie',
                                   r5_manifest_sha256=digest(r5/'best_config.json')))
    from train.shared.artifacts import Experiment
    f,p=predictions; dest=OUT/'validation'; dest.mkdir(exist_ok=True); out=object.__new__(Experiment); out.path=dest
    out.predictions('R5-C3',p,f[0],f[3],score_mask(f[0]),*f[4]); print('Selected',choice,flush=True)


def local_design(w,h,s):
    f=[bilinear(w[:,k],s) for k in range(3)]; current=f[-1]; u,v=current[...,2],current[...,3]
    angle=h[:,None,None]*(np.pi/12); ones=np.ones_like(u)
    change=current[...,2:]-f[0][...,2:]; speed=np.hypot(u,v)
    parts=[current,f[0][...,2:],f[1][...,2:],np.stack((ones*np.sin(angle),ones*np.cos(angle),speed),axis=-1),
           *np.gradient(current[...,2:],axis=(1,2)),change,change*speed[...,None]]
    return torch.from_numpy(np.concatenate(parts,axis=-1).astype('float32')).reshape(len(w),2450,-1).transpose(0,1)


def residual_fit(x,y):
    y=torch.from_numpy(y).reshape(len(y),2450,2).transpose(0,1); results=[]
    for a,z in zip(x.contiguous().split(128),y.split(128)):
        mu=a.mean(1,keepdim=True); sd=a.std(1,keepdim=True,unbiased=False).clamp_min(1e-4)
        o=z.mean(1,keepdim=True); v=(a-mu)/sd; g=v.transpose(1,2)@v; g.diagonal(dim1=-2,dim2=-1).add_(2*len(a[0]))
        results.append(dict(mu=mu,sd=sd,intercept=o,weights=torch.cholesky_solve(v.transpose(1,2)@(z-o),torch.linalg.cholesky(g))))
    return results


def residual_predict(w,h,static,state):
    design=local_design(w,h,static).contiguous().split(128)
    return torch.cat([(a-s['mu'])/s['sd']@s['weights']+s['intercept'] for a,s in zip(design,state)]).transpose(0,1).contiguous().numpy().reshape(len(w),70,35,2)


def build(d,cuts,lock):
    choice=read(OUT/'selection.json')['chosen']; digest=r3submit.digest
    p=r3submit.OUT; ref=read(p/'manifest.json'); recipe,*_=r3submit.frozen_recipe(); assert ref['recipe']==recipe
    for name,sha in ref['checkpoint_sha256'].items(): assert digest(p/'checkpoints'/name)==sha
    for name,sha in ref['train_input_sha256'].items(): assert digest(Path('data')/name)==sha
    for name,sha in ref['source_sha256'].items(): assert digest(Path(name))==sha
    assert digest(p/'normalizer.npz')==ref['normalizer_sha256'] and digest(p/'submission.csv')==ref['csv_sha256']
    h=d.times.hour.to_numpy(dtype=np.int64); w,m=temporal_windows(d.x,d.times)
    xs=[]; ys=[]; starts=[]
    for c in DEV:
        f=fold(d,cuts[c]); _,ix=split_indices(d.times,*cuts[c]); base=historic(c,f)['R3']; starts.append(ix)
        xs.append(local_design(w[ix],h[ix],d.static)); ys.append(d.y[ix,...,2:]-base[...,2:])
    tick=perf_counter(); residual=residual_fit(torch.cat(xs,dim=1),np.concatenate(ys))
    f=fold(d,cuts['C3']); _,ix=split_indices(d.times,*cuts['C3']); old=historic('C3',f)
    check=old['R3'][...,2:]+WEIGHT_R4*residual_predict(w[ix],h[ix],d.static,residual)
    np.testing.assert_allclose(check,old['R4'][...,2:],atol=2e-6,rtol=1e-6)
    torch.save(residual,OUT/'r4-oof.pt')
    if choice=='R5':
        n,s=spectral_fit(d,np.arange(len(h)),w,m,h); torch.save(s,OUT/'r5-spectral.pt'); np.savez(OUT/'r5-normalizer.npz',**asdict(n))
    fitting=perf_counter()-tick
    with np.load('data/test.npz',allow_pickle=False) as z: x=z['X']; stamps=z['times'].astype(str)
    t=pd.DatetimeIndex(pd.to_datetime(stamps,format='%Y%m%d%H',utc=True)); hours=t.hour.to_numpy(dtype=np.int64)
    assert x.shape==(792,17,13,4) and t.is_monotonic_increasing and not t.has_duplicates and np.isfinite(x).all()
    wt,mt=temporal_windows(x,t); assert t[0]-d.times[-1]>pd.Timedelta(hours=2)
    delta=residual_predict(wt,hours,d.static,residual)
    q=spectral_predict(n,s,wt,mt,hours) if choice=='R5' else None
    original=pd.read_csv(p/'submission.csv',dtype=str); sample=pd.read_csv('data/sample_submission.csv',dtype=str); cols=['id','RH','T','U','V']
    assert list(original)==cols and list(sample)==cols and original.id.equals(sample.id) and original.id.is_unique and len(original)==646800
    ids=original.id.str.split('_',expand=True); ti=pd.Index(stamps).get_indexer(ids[0]); rr=ids[1].astype(int).to_numpy(); cc=ids[2].astype(int).to_numpy()
    assert (ti>=0).all() and (rr<70).all() and (cc<35).all() and score_mask(t)[ti].all()
    np.testing.assert_array_equal(np.sort((ti*70+rr)*35+cc),(np.flatnonzero(score_mask(t))[:,None]*2450+np.arange(2450)).ravel())
    # %.9g in submission 1 round-trips to the original float32 wind exactly.
    old_wind=original[['U','V']].to_numpy(dtype=np.float32)
    wind=old_wind+WEIGHT_R4*delta[ti,rr,cc]
    if q is not None: wind+=WEIGHT_R5*(q[ti,rr,cc,2:]-wind)
    result=original.copy()
    for j,key in enumerate(('U','V')): result[key]=[format(v,'.9g') for v in wind[:,j]]
    file=OUT/'submission.csv'; tmp=file.with_suffix('.tmp'); result.to_csv(tmp,index=False,lineterminator='\n'); tmp.replace(file)
    saved=pd.read_csv(file,dtype=str); assert saved.id.equals(sample.id) and saved[['RH','T']].equals(original[['RH','T']])
    assert np.isfinite(saved[cols[1:]].to_numpy(dtype=float)).all() and saved.RH.astype(float).between(0,100).all()
    np.testing.assert_array_equal(saved[['U','V']].to_numpy(dtype=np.float32),wind)
    assert digest(p/'submission.csv')==ref['csv_sha256']
    write(OUT/'manifest.json',dict(choice=choice,rows=len(saved),columns=cols,units=['%','K','m/s','m/s'],
         csv_sha256=digest(file),r3_csv_sha256=ref['csv_sha256'],selection_sha256=digest(OUT/'selection.json'),
         weights=dict(r4=.25,r5=.2 if choice=='R5' else 0),r4_oof_folds=list(DEV),train_hours=len(h),
         cpu_fit_seconds=fitting,prior_checkpoints=ref['checkpoint_sha256'], artifacts_sha256={f.name:digest(f) for f in OUT.glob('*.pt')}))
    print('CSV verified',digest(file),'CPU fit seconds',fitting,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser(); arg.add_argument('stage',choices=['verify','build']); args=arg.parse_args()
    torch.set_num_threads(3); _,lock,cuts=contract(); OUT.mkdir(parents=True,exist_ok=True); d=load_dataset()
    (verify(d,cuts) if args.stage=='verify' else build(d,cuts,lock))
