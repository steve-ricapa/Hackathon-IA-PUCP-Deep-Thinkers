"""Development-first integration. A/B mixes are fixed before C3 is opened."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from train.agent_a.round6.integrate import WORKTREE, blocks, fold, historic, load_model, measure
from train.shared.data import load_dataset
from .run import A, ROOT, DEV, contract, obtain, pooled, read, write, export_mean

I=A/'integration'


def intake(tag,h):
    homes=[A] if tag=='A' else [ROOT/'agent_b',WORKTREE/'round7/agent_b']
    for home in homes:
        for name in ('DEVELOPMENT','DONE'):
            p=home/f'{name}.json'
            if p.is_file():
                raw=p.read_bytes(); data=read(p)
                if data['protocol_sha256']!=h: raise ValueError(f'Protocol mismatch: {p}')
                return home,data['models'],str(p.resolve()),sha256(raw).hexdigest()
    raise SystemExit(f'Waiting for {tag} DEVELOPMENT/DONE')


def specs(ma,mb):
    result={'R4':[]}
    full=list(ma); wind=list(mb)
    for a in full:
        for w in (.15,.30,.50): result[f'A/{a}@{w}']=[('A',a,w)]
    for b in wind:
        for w in (.15,.30,.50): result[f'B/{b}@{w}']=[('B',b,w)]
        for a in full: result[f'A/{a}+B/{b}']=[('A',a,.15),('B',b,.15)]
    return result


def apply(base, arrays, parts):
    q=base.astype('float64')
    for tag,n,w in parts:
        s=slice(None) if tag=='A' else slice(2,4)
        q[...,s]+=w*(arrays[tag,n][...,s].astype('float64')-base[...,s])
    return q.astype('float32')


def freeze(d,cuts,h):
    if (I/'frozen.json').exists(): raise SystemExit('Already frozen')
    inputs={k:intake(k,h) for k in 'AB'}; candidates=specs(*(inputs[k][1] for k in 'AB'))
    scores={k:{} for k in candidates}; stability={k:{} for k in candidates}
    for c in DEV:
        f=fold(d,cuts[c]); base=historic(c,f)['R4']
        arr={(tag,k):load_model(home,m,c,f) for tag,(home,models,_,_) in inputs.items() for k,m in models.items()}
        for (tag,_),values in arr.items():
            if tag=='B': np.testing.assert_array_equal(values[...,:2],base[...,:2])
        for k,p in candidates.items():
            pred=apply(base,arr,p); scores[k][c]=measure(pred,f); stability[k][c]=blocks(pred,base,f)
    pp={k:pooled(list(v.values())) for k,v in scores.items()}; eligible=[]
    for k,p in pp.items():
        ds=[b['delta'] for c in DEV for b in stability[k][c]['7']]
        if p['official']-pp['R4']['official']>=.003 and all(scores[k][c]['official']>=scores['R4'][c]['official'] for c in DEV) and sum(x>0 for x in ds)>len(ds)//2:
            eligible.append(k)
    winner=max(eligible,key=lambda k:pp[k]['official'],default='R4')
    write(I/'frozen.json',dict(protocol_sha256=h,selected=winner,parts=candidates[winner],scores=scores,pooled=pp,blocks=stability,
                             inputs={k:dict(path=v[2],sha256=v[3]) for k,v in inputs.items()},qualified=bool(eligible)))
    print('Frozen:',winner,pp[winner]['official'], 'development gate:',bool(eligible),flush=True)


def final(d,cuts,h,lock):
    p=read(I/'frozen.json'); assert p['protocol_sha256']==h
    if (I/'C3.json').exists(): raise SystemExit('Already evaluated')
    if not p['qualified']: raise SystemExit('No qualified candidate; C3 stays closed')
    inputs={}
    for k,v in p['inputs'].items():
        path=Path(v['path']); assert sha256(path.read_bytes()).hexdigest()==v['sha256']; inputs[k]=(path.parent,read(path)['models'])
    b_entries={}
    for tag,k,w in p['parts']:
        if tag=='B':
            home,src=inputs[tag]; done=home/'DONE.json'
            if not done.exists(): raise SystemExit('Pending B C3')
            bd=read(done); assert bd['protocol_sha256']==h; entry=bd['models'][k]
            if 'C3' not in entry['predictions']: raise SystemExit('Pending B C3')
            assert all(entry['predictions'][c]==src[k]['predictions'][c] for c in DEV)
            assert entry.get('metadata')==src[k].get('metadata'); b_entries[k]=entry
    f=fold(d,cuts['C3']); base=historic('C3',f)['R4']; arrays={}
    for tag,key,w in p['parts']:
        home,models=inputs[tag]
        if tag=='B':
            arrays[tag,key]=load_model(home,b_entries[key],'C3',f)
            np.testing.assert_array_equal(arrays[tag,key][...,:2],base[...,:2])
        else:
            m=models[key]['metadata']; preds=[obtain(d,'C3',cuts['C3'],m['arm'],s,lock) for s in m['seeds']]
            arrays[tag,key]=np.mean(preds,axis=0,dtype='float64').astype('float32')
    candidate=apply(base,arrays,p['parts']); export_mean(d,cuts,'frozen-combination',{'C3':candidate})
    r=measure(candidate,f); q=measure(base,f); passed=r['official']>=q['official']-.001
    write(I/'C3.json',dict(recipe=p['selected'],metrics=r,reference=q,blocks=blocks(candidate,base,f),qualified=passed))
    print('C3:',r,'release candidate:',passed,flush=True)


if __name__=='__main__':
    par=argparse.ArgumentParser(); par.add_argument('stage',choices=['freeze','final']); args=par.parse_args()
    torch.set_num_threads(2); h,lock,cuts=contract(); d=load_dataset()
    if args.stage=='freeze': freeze(d,cuts,h)
    else: final(d,cuts,h,lock)
