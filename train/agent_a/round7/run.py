"""Four matched-budget arms, nested epoch selection, conditional seed confirmation."""
import argparse
import hashlib
import os
from dataclasses import asdict
from pathlib import Path
from threading import Timer
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from train.agent_a.gpu import gpu_lock
from train.agent_a.round2.run import pooled
from train.agent_a.round3.integrate import blend
from train.agent_a.round3.protocol import read,write
from train.agent_a.round6.integrate import blocks,checked,fold,historic,measure
from train.shared.artifacts import Experiment
from train.shared.data import Dataset,load_dataset,split_indices
from train.shared.metrics import score_mask,evaluate
from train.shared.preprocess import Normalizer,temporal_windows
from train.shared.training import infer
from .model import Model

ROOT=Path('.private/experiments/round7'); A=ROOT/'agent_a'; DEV=('C0','C1','C2')
ARMS=('CNN','FNO','REFINE','HOURS'); EPOCHS=18; CHECK=(12,15,18)


def contract():
    p=ROOT/'protocol.json'; h=hashlib.sha256(p.read_bytes()).hexdigest(); q=read(p)
    assert h==(ROOT/'READY').read_text().strip(); lock=Path(q['paths']['gpu_lock']); assert lock.is_absolute() and lock.is_file()
    return h,lock,{k:(v['start'],v['end_exclusive']) for k,v in q['folds'].items()}


def training(d,tr,arm,seed,epoch,lock,va=None,check=()):
    h=d.times.hour.to_numpy(dtype=np.int64); stop=len(h) if va is None else va[-1]+1
    w,m=temporal_windows(d.x[:stop],d.times[:stop]); n=Normalizer.fit(d.x[tr],d.y[tr],h[tr]); x=lambda i:(n.inputs(w[i]),h[i],m[i])
    y=n.targets(d.y[tr],h[tr]); weights=np.ones(len(tr),np.float32)
    if arm=='HOURS': weights[h[tr]%3==0]=1.5; weights/=weights.mean()
    rows=[]; best=-10.; selected=None; pred=None
    with gpu_lock(lock) as wait:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(seed)
            model=Model(d.static,arm).cuda(); count=sum(p.numel() for p in model.parameters())
            gpu=lambda z:torch.from_numpy(z).cuda()
            tt=tuple(map(gpu,x(tr))); yy=gpu(y); wt=gpu(weights)
            vv=tuple(map(gpu,x(va))) if va is not None else None
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
            schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=EPOCHS*((len(tr)+31)//32))
            order=np.arange(len(tr)); rng=np.random.RandomState(seed)
            for e in range(1,epoch+1):
                tick=perf_counter(); model.train(); rng.shuffle(order); acc=torch.zeros((),device='cuda')
                for i in gpu(order).split(32):
                    opt.zero_grad(set_to_none=True); q=model(*(t[i] for t in tt)); loss=((q-yy[i]).square().mean((1,2,3))*wt[i]).mean()
                    loss.backward(); opt.step(); schedule.step(); acc+=loss.detach()*len(i)
                row=dict(epoch=e,loss=float(acc.item()/len(tr)),seconds=perf_counter()-tick)
                if not np.isfinite(row['loss']): raise FloatingPointError(row)
                if e in check:
                    pred=n.physical(infer(model,*vv,64),h[va]); ms=evaluate(pred,d.y[va],d.times[va],n.clim[h[va]])
                    row['metrics']=ms
                    if ms['official']>best: best=ms['official']; selected=e
                rows.append(row)
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            peak=[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
        finally:
            model=tt=yy=wt=vv=opt=schedule=q=loss=acc=None
            torch.cuda.synchronize(); torch.cuda.empty_cache()
    return dict(epoch=selected or epoch, parameters=count,peak_mib=peak, rows=rows,training_s=sum(r['seconds'] for r in rows),wait_s=wait),n,state,pred


def obtain(d,c,bounds,arm,seed,lock):
    path=A/'runs'/arm/str(seed)/c
    if (path/'summary.json').is_file(): return checked([path/'prediction.npz'],fold(d,bounds))[0]
    start,end=bounds; inner=((pd.Timestamp(start)-pd.Timedelta(days=7)).strftime('%Y-%m-%d'),start)
    tr,va=split_indices(d.times,*inner)
    audit,_,_,_=training(d,tr,arm,seed,EPOCHS,lock,va,CHECK)
    tr,va=split_indices(d.times,start,end); e=audit['epoch']
    summ,n,state,pred=training(d,tr,arm,seed,e,lock,va,(e,))
    out=Experiment(path); times=d.times[va]
    torch.save(dict(state_dict=state,epoch=e,seed=seed,arm=arm),path/'best.pt'); np.savez(path/'normalizer.npz',**asdict(n))
    out.predictions('prediction',pred,times,d.static,score_mask(times),*bounds)
    out.json('summary',dict(inner=audit,outer=summ)); f=fold(d,bounds); saved=checked([path/'prediction.npz'],f)[0]
    assert measure(saved,f)==summ['rows'][-1]['metrics']; print(arm,seed,c,e,measure(saved,f)['official'],flush=True)
    return saved


def rank(cuts,d,preds):
    f={c:fold(d,cuts[c]) for c in DEV}; base={c:historic(c,f[c])['R4'] for c in DEV}
    rows={}; results={}; stable={}
    for key,ps in preds.items():
        rows[key]={c:measure(ps[c],f[c]) for c in DEV}; results[key]={}; stable[key]={}
        for w in (.15,.30,.50):
            mixed={c:blend([base[c],ps[c]],np.array([[1-w]*4,[w]*4])) for c in DEV}
            results[key][str(w)]={c:measure(mixed[c],f[c]) for c in DEV}
            stable[key][str(w)]={c:blocks(mixed[c],base[c],f[c]) for c in DEV}
    return dict(single=rows, blends=results,blocks=stable,reference={c:measure(base[c],f[c]) for c in DEV})


def eligible(r,key,w,threshold):
    cur=r['blends'][key][w]; ref=r['reference']; delta=pooled(list(cur.values()))['official']-pooled(list(ref.values()))['official']
    blocks0=[q['delta'] for c in DEV for q in r['blocks'][key][w][c]['7']]
    return delta>=threshold and all(cur[c]['official']>=ref[c]['official'] for c in DEV) and sum(x>0 for x in blocks0)>len(blocks0)//2


def export_mean(d,cuts,key,preds):
    path=A/'models'/key; path.mkdir(parents=True,exist_ok=True); out=object.__new__(Experiment); out.path=path
    for c,p in preds.items():
        t,_,_,s,b=fold(d,cuts[c]); out.predictions(c,p,t,s,score_mask(t),*b)


def develop(d,cuts,lock,h):
    end=d.times.searchsorted(pd.Timestamp(cuts['C3'][0],tz='UTC')); d=Dataset(d.x[:end],d.y[:end],d.times[:end],d.static)
    preds={}
    for arm in ARMS:
        preds[arm]={c:obtain(d,c,cuts[c],arm,0,lock) for c in DEV}
        write(A/'screen.json',rank(cuts,d,preds))
    report=rank(cuts,d,preds); wins=[]
    for arm in ARMS[1:]:
        for w,v in report['blends'][arm].items():
            if eligible(report,arm,w,.001): wins.append((pooled(list(v.values()))['official'],arm))
    confirmed={}; models={}
    if wins:
        best=max(wins)[1]
        for arm in ('CNN',best):
            confirmed[arm]={c:np.mean([obtain(d,c,cuts[c],arm,s,lock) for s in (0,1,2)],axis=0,dtype='float64').astype('float32') for c in DEV}
            export_mean(d,cuts,arm,confirmed[arm]); models[arm]=dict(predictions={c:f'models/{arm}/{c}.npz' for c in DEV},metadata=dict(seeds=[0,1,2],arm=arm))
        write(A/'confirmed.json',rank(cuts,d,confirmed))
    write(A/'DEVELOPMENT.json',dict(protocol_sha256=h,models=models))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['development']); p.parse_args()
    if (A/'DEVELOPMENT.json').is_file(): raise SystemExit('Already published')
    timer=Timer(55*60,lambda:os._exit(124)); timer.daemon=True; timer.start()
    torch.set_num_threads(2); h,lock,cuts=contract(); develop(load_dataset(),cuts,lock,h); timer.cancel()
