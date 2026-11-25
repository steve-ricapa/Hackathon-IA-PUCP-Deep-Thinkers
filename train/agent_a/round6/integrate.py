"""Read-only prediction intake; choose fixed blends on development only."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from train.agent_a.round3.integrate import blend
from train.shared.data import load_dataset
from train.shared.artifacts import Experiment, aligned_predictions
from train.shared.metrics import evaluate, score_mask
from .run import ROOT, A, DEV, contract, metric_parts, pooled, read, write

I=A/'integration'; R3=ROOT.parent/'round3'
WORKTREE=Path.cwd().parent/'Hackathon-wind-optimization'/'.private/experiments'


def fold(d,bounds):
    _,va,h,n=metric_parts(d,bounds)
    return d.times[va],d.y[va],n.clim[h[va]],d.static,bounds


def checked(paths,f):
    t,_,_,s,b=f; meta,arrays=aligned_predictions(paths)
    for k,v in [('times',t.strftime('%Y%m%d%H')),('scored',score_mask(t)),('wrf_lats',s['wrf_lats']),
                ('wrf_lons',s['wrf_lons']),('start',b[0]),('end_exclusive',b[1])]:
        np.testing.assert_array_equal(meta[k],v)
    return arrays


def r3(c,f):
    if c=='C3': return checked([R3/'integration/chosen/C3.npz'],f)[0]
    entries={a:read(R3/f'agent_{a.lower()}/DEVELOPMENT.json')['models'] for a in 'AB'}
    paths=[]; weights=[]
    for k,w in read(R3/'integration/frozen.json')['weights'].items():
        a,n=k.split('/'); q=entries[a][n]['predictions'].get(c)
        if q is None:
            if c!='C0': raise ValueError(f'Incomplete R3: {k} {c}')
            continue
        paths.append(R3/f'agent_{a.lower()}'/q); weights.append(w)
    w=np.array(weights)
    if c=='C0': w=w/w.sum(0)  # Historical R4/R5 convention; not the full frozen R3.
    return blend(checked(paths,f),w)


def measure(p,f):
    t,y,cl,*_=f; return evaluate(p,y,t,cl)


def blocks(p,base,f):
    t,y,cl,_,b=f; days=(t.normalize()-pd.Timestamp(b[0],tz='UTC')).days
    out={}
    for n in (3,7):
        stats=[]
        for pos in sorted(set(days//n)):
            ix=days//n==pos
            if not score_mask(t[ix]).any(): continue
            q=evaluate(p[ix],y[ix],t[ix],cl[ix]); r=evaluate(base[ix],y[ix],t[ix],cl[ix])
            stats.append(dict(start=t[ix][0].strftime('%Y-%m-%d'),hours=q['hours'],delta=q['official']-r['official']))
        out[str(n)]=stats
    return out


def historic(c,f):
    out={'R3':r3(c,f)}
    p=R3/'agent_a/eligible/starter_mean3'/f'{c}.npz'
    if p.is_file(): out['starter_mean3']=checked([p],f)[0]
    for n,key in [(4,'oof-0.25'),(5,'ensemble-05-1')]:
        if n==5 and c=='C3': continue  # Never create a new R5 result.
        path=WORKTREE/f'round{n}/agent_b/runs/{key}/{c}/predictions.npz'
        if path.is_file(): out[f'R{n}']=checked([path],f)[0]
    return out


def hashfile(p): return sha256(p.read_bytes()).hexdigest()


def manifest(root,h,stage):
    p=root/f'{stage}.json'
    if not p.is_file(): return None
    m=read(p)
    if m['protocol_sha256']!=h: raise ValueError(f'Protocol mismatch: {p}')
    return m


def b_development(h):
    for root in (ROOT/'agent_b',WORKTREE/'round6/agent_b'):
        for stage in ('DEVELOPMENT','DONE'):
            m=manifest(root,h,stage)
            if m is not None and all(set(DEV)<=set(x['predictions']) for x in m['models'].values()):
                return root,stage,m
    return None


def load_model(root,entry,c,f):
    path=(root/entry['predictions'][c]).resolve()
    if not path.is_relative_to(root.resolve()): raise ValueError(f'Path outside agent results: {path}')
    return checked([path],f)[0]


def candidates(ma,mb):
    out={'R3':[]}
    for name in ma:
        out['A/'+name]=[('A/'+name,1.,[0,1,2,3])]
        for w in (.15,.30):
            out[f'R3+A/{name}@{w}']=[('A/'+name,w,[0,1,2,3])]
    for name in mb:
        for w in (.15,.30):
            out[f'R3+B/{name}@{w}']=[('B/'+name,w,[2,3])]
        for a in ma:
            out[f'R3+A/{a}+B/{name}']=[('A/'+a,.15,[0,1,2,3]),('B/'+name,.15,[2,3])]
    return out


def compose(base,parts,arrays):
    w=np.ones(4); p=np.zeros_like(base,dtype=np.float64)
    for k,a,bands in parts:
        p[...,bands]+=arrays[k][...,bands]*np.float64(a); w[bands]-=a
    assert np.all(w>=0)
    return (p+base*w).astype('float32')


def develop(d,cuts,h):
    if (I/'frozen.json').exists(): raise SystemExit('Already frozen')
    aa=manifest(A,h,'DEVELOPMENT'); bb=b_development(h)
    if aa is None: raise SystemExit('Pending A DEVELOPMENT')
    ma=aa['models']; mb={} if bb is None else bb[2]['models']; book=candidates(ma,mb)
    scores={i:{} for i in book}; hist={}; stability={i:{} for i in book}
    for c in DEV:
        f=fold(d,cuts[c]); history=historic(c,f); base=history['R3']
        hist[c]={n:measure(p,f) for n,p in history.items()}
        arrays={'A/'+n:load_model(A,x,c,f) for n,x in ma.items()}
        if bb is not None: arrays.update({'B/'+n:load_model(bb[0],x,c,f) for n,x in mb.items()})
        for n,parts in book.items():
            p=compose(base,parts,arrays); scores[n][c]=measure(p,f); stability[n][c]=blocks(p,base,f)
    pool={n:pooled(list(v.values())) for n,v in scores.items()}; baseline=pool['R3']['official']
    eligible=[n for n in book if pool[n]['official']>baseline and
              all(scores[n][c]['official']>=scores['R3'][c]['official'] for c in DEV) and
              sum(x['delta']>0 for c in DEV for x in stability[n][c]['7'])>=4]
    best=max(eligible,key=lambda n:pool[n]['official'],default='R3')
    report=dict(protocol_sha256=h,history=hist,scores=scores,pooled=pool,blocks=stability,
                selected=best,parts=book[best],hashes={'A':hashfile(A/'DEVELOPMENT.json')})
    if bb is None:
        write(I/'preview.json',report); raise SystemExit('Pending B DEVELOPMENT/DONE; preview saved, C3 not opened')
    root,stage,_=bb
    report['B_root']=str(root.resolve()); report['B_stage']=stage
    report['hashes']['B']=hashfile(root/f'{stage}.json')
    write(I/'frozen.json',report)
    print('Frozen:',best,pool[best]['official'],flush=True)


def finish(d,cuts,h):
    if (I/'report.json').is_file(): raise SystemExit('Already reported')
    gate=read(I/'frozen.json'); assert gate['protocol_sha256']==h
    assert gate['hashes']['A']==hashfile(A/'DEVELOPMENT.json')
    a=manifest(A,h,'DONE')
    if a is None: raise SystemExit('Pending A DONE')
    root=Path(gate['B_root']); assert gate['hashes']['B']==hashfile(root/f'{gate["B_stage"]}.json')
    original=read(A/'DEVELOPMENT.json')['models']; b=manifest(root,h,'DONE')
    mb=read(root/f'{gate["B_stage"]}.json')['models']; parts=gate['parts']
    for k,_,_ in parts:
        if k.startswith('B/') and (b is None or 'C3' not in b['models'][k[2:]]['predictions']):
            raise SystemExit('Pending selected B C3 predictions')
    f=fold(d,cuts['C3']); historical=historic('C3',f); base=historical['R3']
    arrays={}
    for tag,source,initial,home in [('A',a,original,A),('B',b,mb,root)]:
        for n,m in (source or {'models':{}})['models'].items():
            if n not in initial or 'C3' not in m['predictions']: continue
            assert all(m['predictions'][k]==initial[n]['predictions'][k] for k in DEV)
            assert m.get('metadata')==initial[n].get('metadata')
            arrays[f'{tag}/{n}']=load_model(home,m,'C3',f)
    p=compose(base,parts,arrays); out=Experiment(I/'chosen'); t,_,_,s,bounds=f
    out.predictions('C3',p,t,s,score_mask(t),*bounds)
    np.testing.assert_array_equal(checked([out.path/'C3.npz'],f)[0],p)
    report={n:measure(q,f) for n,q in {**historical,**arrays,'chosen':p}.items()}
    write(I/'report.json',dict(selected=gate['selected'],C3=report,blocks=blocks(p,base,f)))
    print(gate['selected'],report['chosen'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['freeze','report']); a=p.parse_args()
    h,_,cuts=contract(); (develop if a.stage=='freeze' else finish)(load_dataset(),cuts,h)
