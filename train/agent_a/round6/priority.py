"""Bounded R6 follow-up. Preserve completed fits; no C3 and no uploader."""
import os
from datetime import datetime, timezone
from threading import Timer

import pandas as pd
import torch

from train.shared.data import Dataset, load_dataset
from .integrate import fold, historic, measure
from .run import A, DEV, contract, pooled, trial, write


def archive_incomplete():
    # Run only after the previous A worker has fully exited.
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for p in (A/'runs').glob('*/*/*/*'):
        if p.is_dir() and not (p/'summary.json').is_file():
            target=A/'interrupted'/stamp/p.relative_to(A/'runs')
            target.parent.mkdir(parents=True,exist_ok=True); p.rename(target)


def main():
    # Hard wall-clock cap including time waiting for the OS lock. Completed runs
    # are durable; Windows releases an interrupted worker's lease on exit.
    timer=Timer(45*60,lambda:os._exit(124)); timer.daemon=True; timer.start()
    torch.set_num_threads(2); _,lock,cuts=contract(); d=load_dataset()
    n=d.times.searchsorted(pd.Timestamp(cuts['C3'][0],tz='UTC')); d=Dataset(d.x[:n],d.y[:n],d.times[:n],d.static)
    archive_incomplete()
    rows={}; out=A/'priority.json'; refs={}
    for c in DEV:
        f=fold(d,cuts[c]); refs[c]=measure(historic(c,f)['starter_mean3'],f)
    for key,kind,mode in [('LOCAL','LOCAL','uniform'),('GLOBAL','GLOBAL','uniform'),
                           ('HYBRID-MATCHED','HYBRID-MATCHED','uniform')]:
        rows[key]=trial(d,cuts,key,kind,mode,lock); write(out,dict(screen=rows,stage='architecture'))
    best=max(rows,key=lambda n:rows[n]['pooled']['official']); kind=rows[best]['kind']
    key=f'{best}-W60'; rows[key]=trial(d,cuts,key,kind,'W60',lock); write(out,dict(screen=rows,stage='seasonal'))
    candidates=[k for k,r in rows.items() if r['pooled']['official']>pooled(list(refs.values()))['official'] and
                sum(r['cuts'][c]['official']>refs[c]['official'] for c in DEV)>=2]
    confirmed={}
    if candidates:
        k=max(candidates,key=lambda n:rows[n]['pooled']['official']); r=rows[k]
        confirmed[k]=trial(d,cuts,k,r['kind'],r['mode'],lock,(0,1,2))
    write(out,dict(screen=rows,confirmed=confirmed,stage='complete'))
    timer.cancel()


if __name__=='__main__': main()
