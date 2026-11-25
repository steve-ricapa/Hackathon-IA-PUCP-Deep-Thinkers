"""Nested chronological screening and fixed refit. Read only official train/static."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from train.agent_a.gpu import gpu_lock
from train.agent_a.round2.run import pooled
from train.agent_a.round3.protocol import read,write
from train.shared.artifacts import Experiment,aligned_predictions
from train.shared.data import Dataset,load_dataset,split_indices
from train.shared.metrics import evaluate,score_mask
from train.shared.preprocess import Normalizer,temporal_windows
from train.shared.training import infer
from .model import RegionalCNN
from pathlib import Path

ROOT=Path('.private/experiments/round6'); A=ROOT/'agent_a'; DEV=('C0','C1','C2')
SCHEDULE=25; CHECK=(15,18,21,25); BATCH=32
SEASON=('W30','W60','W90','DYN60','DATE','FT30')


def contract():
    raw=(ROOT/'protocol.json').read_bytes(); h=sha256(raw).hexdigest(); p=read(ROOT/'protocol.json')
    assert h==(ROOT/'READY').read_text().strip()
    lock=Path(p['paths']['gpu_lock']); assert lock.is_absolute() and lock.is_file()
    return h,lock,{c:(v['start'],v['end_exclusive']) for c,v in p['folds'].items()}


def metric_parts(d,bounds):
    tr,va=split_indices(d.times,*bounds); h=d.times.hour.to_numpy(dtype=np.int64)
    norm=Normalizer.fit(d.x[tr],d.y[tr],h[tr]); return tr,va,h,norm


def fit_stats(norm,y,h,weights):
    recent=np.stack([np.average(y[h==i],axis=0,weights=weights[h==i]) for i in range(24)]).astype('float32')
    clim=(.25*norm.clim+.75*recent).astype('float32')
    return Normalizer(norm.x_mean,norm.x_sd,clim,(y-clim[h]).std((0,1,2)))


def train(d,bounds,kind,mode,seed,path,lock,fixed=None):
    if (path/'summary.json').is_file(): return read(path/'summary.json')
    tr,va,h,ref=metric_parts(d,bounds); norm=ref
    age=np.asarray((pd.Timestamp(bounds[0],tz='UTC')-d.times[tr])/pd.Timedelta(days=1))
    w=np.ones(len(tr),dtype='float32')
    if mode in ('W30','W60','W90'):
        w=np.exp2(-age/int(mode[1:])).astype('float32'); w/=w.mean()
    if mode=='DYN60': norm=fit_stats(ref,d.y[tr],h[tr],np.exp2(-age/60))
    stop=va[-1]+1; x,m=temporal_windows(d.x[:stop],d.times[:stop]); context=h
    if mode=='DATE':
        angle=np.asarray(d.times.dayofyear)*2*np.pi/366
        context=np.stack((h,np.sin(angle),np.cos(angle)),1).astype('float32')
    def cpu(idx): return tuple(torch.from_numpy(z) for z in (norm.inputs(x[idx]),context[idx],m[idx]))
    t,v=cpu(tr),cpu(va); y0=torch.from_numpy(norm.targets(d.y[tr],h[tr])); tval=d.times[va]
    out=Experiment(path); np.savez(path/'normalizer.npz',**asdict(norm))
    rng=np.random.RandomState(seed); order=np.arange(len(tr)); history=[]; best=-10.; epoch=0; count=0; score=None
    with gpu_lock(lock) as wait:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(seed)
            model=RegionalCNN(d.static,kind,mode=='DATE').cuda(); count=sum(p.numel() for p in model.parameters())
            ti,vi=(tuple(z.cuda() for z in p) for p in (t,v)); y=y0.cuda(); wt=torch.from_numpy(w).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
            lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=SCHEDULE*((len(tr)+31)//32))
            recent=np.flatnonzero(age<=30); k=fixed or max(CHECK)
            # FT fine-tunes each candidate checkpoint on the same recent observations.
            for ep in range(1,k+1):
                start=perf_counter(); model.train(); rng.shuffle(order); acc=torch.zeros((),device='cuda')
                for j in torch.from_numpy(order).cuda().split(BATCH):
                    opt.zero_grad(set_to_none=True); q=model(*(z[j] for z in ti)); loss=((q-y[j]).square().mean((1,2,3))*wt[j]).mean()
                    loss.backward(); opt.step(); lr.step(); acc+=loss.detach()*len(j)
                row=dict(epoch=ep,loss=float(acc.item()/len(tr)),seconds=perf_counter()-start)
                if not np.isfinite(row['loss']): raise FloatingPointError(row)
                if ep==fixed or fixed is None and ep in CHECK:
                    if mode=='FT30':
                        start=perf_counter(); base={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
                        ft=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001); frng=np.random.RandomState(900+seed)
                        for _ in range(3):
                            for j in torch.from_numpy(frng.permutation(recent)).cuda().split(BATCH):
                                ft.zero_grad(set_to_none=True); loss=(model(*(z[j] for z in ti))-y[j]).square().mean(); loss.backward(); ft.step()
                        torch.cuda.synchronize(); row['seconds']+=perf_counter()-start; ft=None
                    p=norm.physical(infer(model,*vi,64),h[va]); score=evaluate(p,d.y[va],tval,ref.clim[h[va]])
                    row['metrics']=score
                    if score['official']>best:
                        best=score['official']; epoch=ep; selected=score
                        if fixed is not None:
                            out.checkpoint(model,ep,score); out.predictions('prediction',p,tval,d.static,score_mask(tval),*bounds)
                    if mode=='FT30': model.load_state_dict(base)
                history.append(row); out.epoch(row)
            vram=[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
        finally:
            model=ti=vi=y=wt=opt=lr=q=loss=acc=ft=None
            torch.cuda.synchronize(); torch.cuda.empty_cache()
    result=dict(epoch=epoch,metrics=selected,config=[kind,mode],seed=seed,bounds=bounds,parameters=count,
                seconds=sum(r['seconds'] for r in history),vram_mib=vram,wait_s=wait)
    out.json('summary',result); print(path.relative_to(A),epoch,round(best,6),flush=True)
    return result


def replay(d,c,bounds,key,seed,kind,mode,lock):
    start,end=bounds; dt=pd.Timestamp(start)-pd.Timedelta(days=7)
    inner=(dt.strftime('%Y-%m-%d'),start)
    path=A/'runs'/key/str(seed)/c
    e=train(d,inner,kind,mode,seed,path/'inner',lock)['epoch']
    return train(d,bounds,kind,mode,seed,path/'outer',lock,fixed=e)


def trial(d,cuts,key,kind,mode,lock,seeds=(0,)):
    per={}
    dest=A/'models'/key; dest.mkdir(parents=True,exist_ok=True)
    for c in DEV:
        runs=[replay(d,c,cuts[c],key,s,kind,mode,lock) for s in seeds]
        per[c]=save_mean(d,cuts[c],dest,c,key,seeds,runs)
    return dict(kind=kind,mode=mode,seeds=list(seeds),cuts=per,pooled=pooled(list(per.values())))


def save_mean(d,bounds,dest,c,key,seeds,runs):
    paths=[A/'runs'/key/str(s)/c/'outer/prediction.npz' for s in seeds]
    meta,p=aligned_predictions(paths); _,va,h,norm=metric_parts(d,bounds); times=d.times[va]
    np.testing.assert_array_equal(meta['times'],times.strftime('%Y%m%d%H'))
    for a,r in zip(p,runs): assert evaluate(a,d.y[va],times,norm.clim[h[va]])==r['metrics']
    pred=np.mean(p,axis=0,dtype=np.float64).astype('float32'); out=object.__new__(Experiment); out.path=dest
    out.predictions(c,pred,times,d.static,score_mask(times),*bounds)
    return evaluate(pred,d.y[va],times,norm.clim[h[va]])


def dev(d,cuts,lock,h):
    if (A/'DEVELOPMENT.json').exists(): return
    # Exclude C3 examples from all training/selection data structures.
    n=d.times.searchsorted(pd.Timestamp(cuts['C3'][0],tz='UTC')); d=Dataset(d.x[:n],d.y[:n],d.times[:n],d.static)
    table={}
    for kind in ('LOCAL','GLOBAL','HYBRID'):
        table[kind]=trial(d,cuts,kind,kind,'uniform',lock)
        write(A/'screen.json',table)
    arch=max(table,key=lambda k:table[k]['pooled']['official']); uniform=table[arch]
    for mode in SEASON:
        key=f'{arch}-{mode}'; table[key]=trial(d,cuts,key,arch,mode,lock)
        write(A/'screen.json',table)
    best=max(table,key=lambda k:table[k]['pooled']['official'])
    final={}
    # Strong uniform control + selected variant. Alternatives are not scored in C3.
    for key in dict.fromkeys(('LOCAL',arch,best)):
        s=table[key]; final[key]=trial(d,cuts,key,s['kind'],s['mode'],lock,(0,1,2))
    write(A/'confirmation.json',dict(architecture=arch,season_control=uniform,screen_winner=best,models=final))
    models={k:dict(predictions={c:f'models/{k}/{c}.npz' for c in DEV},metadata={j:v[j] for j in ('kind','mode','seeds')}) for k,v in final.items()}
    write(A/'DEVELOPMENT.json',dict(protocol_sha256=h,models=models))


def final(d,cuts,lock,h):
    if (A/'DONE.json').exists(): return
    gate=read(A/'integration/frozen.json'); assert gate['protocol_sha256']==h
    assert gate['hashes']['A']==sha256((A/'DEVELOPMENT.json').read_bytes()).hexdigest()
    manifest=read(A/'DEVELOPMENT.json'); table={}
    for key,x in manifest['models'].items():
        c='C3'; m=x['metadata']; seeds=m['seeds']
        runs=[replay(d,c,cuts[c],key,s,m['kind'],m['mode'],lock) for s in seeds]
        table[key]=save_mean(d,cuts[c],A/'models'/key,c,key,seeds,runs)
        x['predictions'][c]=f'models/{key}/{c}.npz'
    write(A/'C3.json',table); write(A/'DONE.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['development','final']); cfg=p.parse_args()
    torch.set_num_threads(2); h,lock,cuts=contract()
    (dev if cfg.stage=='development' else final)(load_dataset(),cuts,lock,h)
