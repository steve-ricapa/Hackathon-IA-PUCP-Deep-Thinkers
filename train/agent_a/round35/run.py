"""R35 command line, E0/E1 only until a separately reviewed freeze."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from train.agent_a.round33.data import load, cache

ROOT=Path('.private/experiments/round35')
E0=np.datetime64('2024-04-07','h'); E1=np.datetime64('2024-04-21','h'); END=np.datetime64('2024-05-05','h')


def write(name,data):
    ROOT.mkdir(parents=True,exist_ok=True); q=ROOT/(name+'.tmp'); q.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8'); q.replace(ROOT/(name+'.json'))


def load_panel(with_y):
    t,x,y,s=load(labels=with_y); p=[cache(t,k) for k in (0,1)]; ids=np.concatenate([a[0] for a in p]); b=np.concatenate([a[1] for a in p]);
    m=t[ids].astype(int)%3==0; return t,x,y,s,ids[m],b[m]


def write_results(rows):
    keys=['cut','arm','hours','score','delta','rmse_rh','rmse_t','rmse_u','rmse_v','speed_rmse','angular_mae','sse_uv_norm','coarse9_recovered','margin_recovered']
    p=ROOT/'RESULTS.tmp'; ROOT.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(keys)
        for cut,v in rows.items():
            for name,z in v.items(): w.writerow([cut,name,z['hours'],z['score'],z['delta'],*z['rmse'],*(z[k] for k in keys[9:])])
    p.replace(ROOT/'RESULTS.csv')


def oracle():
    from .diagnostics import patch_oracles, solar
    from train.agent_a.round16.operators import Grid
    t,x,y,s,ids,b=load_panel(True); lo,la=np.meshgrid(s['wrf_lons'],s['wrf_lats']); _,h,e,_=solar(t[ids],la,lo)
    report=patch_oracles(t[ids],y[ids],b,Grid(s,9),t,y,ids,(h>=13.5)&(e>=0),s)
    write('oracles',report); write_results({k+'/oracle':v for k,v in report['scores'].items()});
    for k,v in report['scores'].items(): print(k,{n:round(q['score'],9) for n,q in v.items()},flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('oracle','models','deepen','predict','audit-history','r10')); a=p.parse_args()
    if a.mode=='oracle': return oracle()
    if a.mode=='r10':
        from .historical import legacy_experiment
        return legacy_experiment()
    from . import campaign
    {'models':campaign.models,'deepen':campaign.deepen,'predict':campaign.predict,'audit-history':campaign.audit_history}[a.mode]()


if __name__=='__main__': main()
