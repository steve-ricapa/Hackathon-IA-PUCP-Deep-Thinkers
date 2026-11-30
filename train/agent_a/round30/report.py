"""Verify saved contracts and print only aggregate R30 metrics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train.agent_a.round27.baseline import CUTS, NS, array_hash, load_prefix, read, sha
from train.agent_a.round28.baseline import ROOT as R28
from .causal import CELLS, ROOT, fold_indices, crop_mask


def main():
    p = argparse.ArgumentParser(); p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); a=p.parse_args()
    root = ROOT/a.device; r = read(root/'result.json'); d = load_prefix(); h = d.times.asi8//NS
    data = array_hash(d.x,d.y,d.times.asi8,*(d.static[k] for k in sorted(d.static)))
    assert r['r28_sha']==sha(R28/'base.json')
    n=0; vram=0.; tick=0.
    print('Reduced/full nodes',int(crop_mask(d.static).sum()),int(np.prod(d.x.shape[1:3])))
    for k,fold in r['folds'].items():
        tr,va,stop,labels = fold_indices(h,*[pd.Timestamp(s,tz='UTC').value//NS for s in CUTS[k]])
        np.testing.assert_array_equal(fold['hours'],h[va][h[va]%3==0]); assert len(tr)==fold['n']
        j = fold['jobs']; assert len(j)==2*len(CELLS)
        assert len({(a['parameters'],a['updates'],a['rows'],a['provenance']['rows_sha']) for a in j.values()})==1
        for name,a in j.items():
            assert a['sha256']==sha(root/k/f'{name}.pt') and a['rows']==len(tr)
            pr = a['provenance']; assert pr['rows_sha']==array_hash(h[tr],h[labels[tr]]) and pr['norm_end']==int(h[stop-1])
            assert pr['data']==data and pr['code']==sha(Path(__file__).with_name('causal.py'))
            vram=max(vram,a['vram_alloc_mib']); tick+=a['seconds']; n+=1
        print(k,len(tr),len(fold['hours']),fold['common_leads'],next(iter(j.values()))['parameters'])
    assert n==48
    for group in ('early','historical'):
        g=r[group]; print(group,'R28',g['base']); print('factors',g['effects'])
        for k,a in g['models'].items():
            print(k,round(a['stats']['score'],9),round(a['blend']['score'],9),round(a['blend_paired']['delta'],9),a['stats']['rmse'],
                  'leads',[round(v['score'],9) for v in a.get('leads',[])])
    for g in ('early','historical'):
        m=r[g]['models'][r['selected']]; print(g,r['selected'],'SSE',m['stats']['sse'],'paired',m['paired'],'blend paired',m['blend_paired'])
    print('Decision',r['selected'],r['gate'],'verified',n,'fit seconds',round(tick,2),'max allocated MiB',round(vram,2),'wall/RSS',read(root/'cost.json'))


if __name__=='__main__': main()
