"""Explicit one-shot upload of the verified competitive build."""
import argparse
import json
import os
from datetime import datetime, timezone
from time import sleep

from train.agent_a.round3 import kaggle_once as kg
from .competitive import OUT, read, write, r3submit


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['status','submit']); a=p.parse_args()
    kg.OUT=OUT; kg.MESSAGE='Round 4 - R3 Ensemble + Frozen OOF Wind Correction'
    before=kg.status(); print(json.dumps(before),flush=True)
    if a.stage=='status': return
    if before.get('visible_count')!=1 or before.get('matches'):
        raise SystemExit('Expected exactly one existing submission and no matching second submission')
    m=read(OUT/'manifest.json'); csv=OUT/'submission.csv'; digest=r3submit.digest
    assert m['rows']==646800 and m['choice']=='R4' and m['csv_sha256']==digest(csv)
    assert m['selection_sha256']==digest(OUT/'selection.json') and m['r3_csv_sha256']==digest(r3submit.OUT/'submission.csv')
    for n,h in m['artifacts_sha256'].items(): assert digest(OUT/n)==h
    with (OUT/'kaggle_attempt.json').open('x',encoding='utf8') as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),csv_sha256=m['csv_sha256'],before=before),f)
        f.flush(); os.fsync(f.fileno())
    rc,text,diag=kg.cli(['submit',kg.SLUG,'-f',str(csv.resolve()),'-m',kg.MESSAGE,'-q'])
    receipt=dict(cli_exit=rc,diagnostic=diag,success_message='successfully submitted' in text.lower(),message=kg.MESSAGE)
    write(OUT/'kaggle_receipt.json',receipt); print(json.dumps(receipt),flush=True)
    for delay in (0,5,10,20,35):
        sleep(delay); result=kg.status(); write(OUT/'kaggle_status.json',result); print(json.dumps(result),flush=True)
        if any(s.get('publicScore') or str(s.get('status')).lower().endswith(('.error','.failed','.cancelled'))
               for s in result.get('matches',[])): break


if __name__=='__main__': main()
