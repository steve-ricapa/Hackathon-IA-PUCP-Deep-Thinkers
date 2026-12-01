"""R36: separate historical oracles from early fit/inference."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round33.data import S
from train.agent_a.round35.circular import polar_oracles
from train.agent_a.round35.diagnostics import metrics,audit_dp,synthesis
from train.agent_a.round35.run import load_panel,E0,E1
from .data import historical,digest
from .rotations import Objective,RANKS,projector

ROOT=Path('.private/experiments/round36')


def write(name,content):
    ROOT.mkdir(parents=True,exist_ok=True); p=ROOT/(name+'.tmp'); p.write_text(json.dumps(content,indent=2,allow_nan=False),encoding='utf-8'); p.replace(ROOT/(name+'.json'))


def freeze():
    sources={k:digest(Path(__file__).with_name(k)) for k in ('data.py','run.py','rotations.py','EXPERIMENTS.md')}
    import train.agent_a.round16.operators as operators
    import train.agent_a.round35.circular as circular
    import train.agent_a.round35.diagnostics as diagnostics
    sources.update({k:digest(Path(v.__file__)) for k,v in [('R16',operators),('R35-circular',circular),('R35-diagnostics',diagnostics)]})
    return dict(sources=sources,ranks=list(RANKS),optimality='multistart local; delta normalized SSE on reconstructed WRF grid',uses_GFS=False,uses_models=False)


def oracle_one(t,b,y,s):
    tick=perf_counter(); g=Grid(s,9); audit=audit_dp(g,s['dem'].shape); b,y=b.astype(float),y.astype(float)
    uv=b[...,2:]; z=y[...,2:]; cb=g.down(uv); cy=g.down(z); exact,radial=polar_oracles(cb,cy)
    brief={}; values={};
    def record(name,c):
        p=synthesis(b,c,g); d=metrics(t,b,y,p,g); d['speed_change_coarse_max']=float(np.max(np.abs(np.linalg.norm(cb,axis=-1)-np.linalg.norm(c,axis=-1))))
        brief[name]=d
    record('R28',cb); record('phi_cell',exact); record('speed_cell',radial)
    exact_gain=brief['phi_cell']['delta']; q=Objective(uv,z,g)
    global_coef=None
    for kind in ('cosine','tiles'):
        old=None
        for rank in RANKS:
            if rank==1 and global_coef is not None:
                old=global_coef; brief['tiles1']=brief['cosine1']; values['tiles1']=values['cosine1']; continue
            a=projector(g.shape,rank,kind)
            warm=None if old is None else np.pad(old,((0,0),(0,rank-old.shape[1])))
            if kind=='tiles' and old is not None:
                prev=projector(g.shape,old.shape[1],kind); warm=(old@prev.T)@a/a.shape[0]
            old,diag=q.solve(a,warm); name=f'{kind}{rank}'; record(name,q.apply(a,old)); values[name]=diag
            if rank==1: global_coef=old
    for k,a in brief.items(): a['fraction_exact_delta']=a['delta']/exact_gain
    return dict(rows=brief,optimizer=values,dp=audit,seconds=perf_counter()-tick)


def pool(outputs):
    samples=list(outputs.values()); n=sum(q['rows']['R28']['hours'] for q in samples); out={}
    for name in samples[0]['rows']:
        ds=[q['rows'][name] for q in samples]; rm=np.sqrt(sum(d['hours']*np.square(d['rmse']) for d in ds)/n); out[name]=dict(hours=n,score=float(1-np.mean(rm/S)),rmse=rm.tolist(),
            sse_uv_norm=sum(d['sse_uv_norm'] for d in ds),coarse_sse=sum(d['coarse_fine_sse9'][0] for d in ds))
    b=out['R28']; ex=out['phi_cell'];
    for d in out.values():
        d.update(delta=d['score']-b['score'],fraction_exact_delta=(d['score']-b['score'])/(ex['score']-b['score']),
            coarse_recovered=1-d['coarse_sse']/b['coarse_sse'])
    return out


def oracles(history):
    if history:
        p=ROOT/'oracle-freeze.json'; f=freeze()
        if p.exists() and f!=json.loads(p.read_text()): raise ValueError('Frozen historical diagnostic changed; abort before reading labels')
        write('oracle-freeze',f); source=historical()
    else:
        t,x,y,s,i,b=load_panel(True); ti=t[i]; source=[(k,ti[m],b[m],y[i[m]],s,'see R28 base.json') for k,m in [('E0',ti<E1),('E1',ti>=E1)]]
    rows={}
    for k,t,b,y,s,h in source:
        rows[k]=oracle_one(t,b,y,s); rows[k]['cache_sha256']=h
        write(('history' if history else 'early')+'-'+k,rows[k]); print(k,{k:round(v['score'],9) for k,v in rows[k]['rows'].items()},flush=True)
    p=pool(rows); write('oracle-history' if history else 'oracle-early',dict(folds=rows,pooled=p)); print('pooled',{k:round(v['score'],9) for k,v in p.items()},flush=True)


def table():
    q={}
    for n in ('oracle-early','oracle-history','models','r10'):
        p=ROOT/(n+'.json')
        if not p.is_file(): continue
        j=json.loads(p.read_text())
        if 'pooled' in j: q[n]=j['pooled']
        for k,v in j['folds'].items():
            if 'rows' in v: q[n+'/'+k]=v['rows']
    p=ROOT/'RESULTS.tmp';
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['panel','arm','hours','score','delta','RH','T','U','V','normalized_uv_sse']);
        for panel,r in q.items():
            for a,v in r.items(): w.writerow([panel,a,v['hours'],v['score'],v['delta'],*v['rmse'],v['sse_uv_norm']])
    p.replace(ROOT/'RESULTS.csv')


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=('oracle-early','oracle-history','models','predict','r10','table')); a=p.parse_args().stage
    if a.startswith('oracle-'): oracles(a=='oracle-history')
    elif a=='table': table()
    elif a=='r10':
        from .native import experiment
        experiment()
    else:
        from .models import experiment, replay
        (experiment if a=='models' else replay)()


if __name__=='__main__': main()
