"""Check the frozen result and print aggregate diagnostics without exposing fields."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train.agent_a.round27.baseline import CUTS, DEV, NS, load_prefix, read, sha
from train.agent_a.round16.operators import Grid
from .evaluate import metric
from .model import lag
from .run import ARMS, BOUNDS, EARLY, ENC, FP32_ATOL, JOINT, PRE, ROOT, SCALES, check_oof


def numbers(rows):
    return metric(np.concatenate([r['sse_hour'] for r in rows]))


def format_values(values, fmt='.4f'):
    return '/'.join(format(x,fmt) for x in values)


def summarize_h12(result, keys):
    for km in map(str,SCALES):
        for label in ('H1','H2'):
            data = [result['h12'][k][km][label]['results'] for k in keys]
            print(km,label,'score, sum SSE coarse/fine, RMSE RH/T/U/V')
            for name in data[0]:
                rows = [r[name] for r in data]; m = numbers(rows)
                c,f = [sum(sum(r['scales'][km][band]) for r in rows) for band in ('coarse','fine')]
                assert all(r['kind']==('ORACLE' if label=='H1' else 'CAUSAL') for r in rows)
                print(f'{name:10} {m["score"]:.9f} {c:.3f} {f:.3f} {format_values(m["rmse"])}')


def summarize_h3(raw, panel, km):
    keys = EARLY if panel=='early' else DEV
    panel = raw[panel]; print('Group',keys,'hours',panel['A']['stats']['hours']); print('name score paired_A blend delta_R28 RMSE SSE coarse/fine/cross rho_fine')
    for name in ARMS:
        r = panel[name]; b = r['scales'][str(km)]
        print(name, f'{r["stats"]["score"]:.9f} {r["paired_A"]["delta"]:+.9f} {r["blend"]["score"]:.9f} {r["blend_vs_r28"]["delta"]:+.9f}',
              format_values(r['stats']['rmse']),format_values([sum(b[k]) for k in ('coarse','fine','cross')],'.3f'),r.get('fine_oracle_fraction'),
              'SSE oficial',format_values(r['stats']['sse'],'.0f'))
    for name,p in panel['comparisons'].items():
        print(name, f'{p["delta"]:+.9f}',format_values(p['weeks'].values(),'+.6f'),
              f'worst={p["worst_exclusion"]:+.9f}',format_values(p['delta_sse'],'.0f'))
    for name in ('A-perfect-fine','C-perfect-fine','C-climate-fine','C-true-coarse'):
        print(name, f'{panel[name]["stats"]["score"]:.9f}')
    print('H3 SSE by scale', {n:{k:[round(sum(v[q]),3) for q in ('coarse','fine','cross')] for k,v in panel[n]['scales'].items()} for n in ('A','C','C-aux')})


def interval(result, keys, hours, name, anchor):
    blocks = []
    for k in keys:
        a,b = [pd.Timestamp(s,tz='UTC').value//NS for s in CUTS[k]]
        h = hours[(hours>=a)&(hours<b)&(hours%3==0)]
        p = result['h34'][k]['results']
        u,v = (np.asarray(p[n]['sse_hour']) for n in (name,anchor)); assert len(u)==len(v)==len(h)
        g = (h-a)//72
        blocks.append([(u[g==i],v[g==i]) for i in np.unique(g)])
    rng = np.random.default_rng(29); diffs = []
    for _ in range(2000):
        a,b = zip(*(s[j] for s in blocks for j in rng.integers(0,len(s),len(s))))
        diffs.append(metric(np.concatenate(a))['score']-metric(np.concatenate(b))['score'])
    return np.quantile(diffs,[.025,.975])


def audit(root, r):
    d = load_prefix()
    h = d.times.asi8//NS
    km = r['scale']; n_jobs = 0; n_oof = 0; largest = np.zeros(3); qs = []
    for name, digest in r['code'].items():
        assert sha(Path(__file__).with_name(name)) == digest, name
    available = lag(h,1)[1] & lag(h,2)[1]
    missing = {key: ([], []) for key in ('A','C')}
    for k in BOUNDS:
        start,end = [pd.Timestamp(s,tz='UTC').value//NS for s in BOUNDS[k]]
        n,m = np.searchsorted(h,[start,end]); hours = h[n:m]; use = hours%3==0
        for scale in SCALES:
            p = root/k/str(scale); q = r['h12'][k][str(scale)]
            largest = np.maximum(largest,q['dp']); n_oof += 1
            for name in ('coarse.pt','coarse-oof.npz'):
                assert sha(p/name)==q['oof']['state_sha' if name.endswith('.pt') else 'sha256']
            assert q['oof']['fit_end']==h[n-1]<hours[0]
            with np.load(p/'coarse-oof.npz',allow_pickle=False) as z:
                check_oof(z['time'],hours,q['oof']['fit_end'],z['coarse'],Grid(d.static,scale).shape)
            assert q['H2']['cnn']['epochs']==ENC and q['H2']['cnn']['rows']==n
            n_jobs += 1
            if k!='S0':
                for arm in ('joint','single'):
                    job = q['H1'][arm]
                    assert job['epochs']==PRE and job['rows']==n and job['sha256']==sha(p/f'wrf-{arm}.pt')
                    n_jobs += 1
        if k=='S0': continue
        z = r['h34'][k]; j = z['jobs']; p = root/k/str(km)
        assert len(j)==len(ARMS)
        assert j['A']['updates']==j['C']['updates']==j['C-aux']['updates']==JOINT*((n+31)//32)
        assert j['A+']['extra_gfs']['updates']==r['h12'][k][str(km)]['H1']['joint']['updates']
        assert j['D']['rows']==j['C-match']['rows']==z['matched_hours']
        assert j['A+']['extra_gfs']['trainable']==j['D']['trainable']
        assert j['B']['trainable']+j['D']['trainable']==j['A']['parameters']
        assert j['A']['provenance']['pretrain'] is None and j['C']['provenance']['pretrain']==sha(p/'wrf-joint.pt')
        oof_src = {q for q,b in BOUNDS.items() if b[1]<=BOUNDS[k][0]}
        assert set(j['D']['provenance']['oof'])==oof_src
        assert all(digest==r['h12'][key][str(km)]['oof']['sha256'] for key,digest in j['D']['provenance']['oof'].items())
        for name, job in j.items():
            assert sha(p/f'{name}.pt')==job['sha256']
            assert job['parameters']==j['A']['parameters']
            row = z['results'][name]
            assert row['kind']=='CAUSAL' and row['stats']['hours']==sum(use)
            if name != 'E': assert row['integrity'] < FP32_ATOL
            n_jobs += 1
        near_gap = ~available[n:m][use]
        qs.append((k,int(near_gap.sum()),int(use.sum())))
        for name,(normal,gaps) in missing.items():
            ss = np.asarray(z['results'][name]['sse_hour'])
            normal.extend(ss[~near_gap]); gaps.extend(ss[near_gap])
    assert n_jobs==111 and n_oof==21
    print('SHA, chronology, budgets:',n_jobs,'jobs /',n_oof,'OOF blocks; DP/F/reconstruction',largest,'missing lag1 or lag2 on scored rows',qs)
    for name,(normal,gaps) in missing.items():
        print(name, 'gap-stratified metric (descriptive, all cuts)',[metric(np.asarray(v)) if v else None for v in (normal,gaps)])
    for label,keys in [('early',EARLY),('historical',DEV)]:
        print(label,'descriptive 72h intervals C-A, C-A+',[interval(r,keys,h,'C',a).tolist() for a in ('A','A+')])


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT/'seed0-cuda'); args = p.parse_args()
    r = read(args.root/'result.json'); print('selection',read(args.root/'selection.json')); print('Gate',r['expansion'])
    audit(args.root,r)
    for name,keys in [('early',EARLY),('historical',DEV)]:
        summarize_h12(r,keys); summarize_h3(r,name,r['scale'])
    cost = read(args.root/'cost.json'); print('Total wall s/RSS MiB',cost['seconds'],cost['rss_mib'])
    for name in ARMS:
        rows = [r['h34'][k]['jobs'][name] for k in CUTS]
        print(name,'params/trainable, s total, max alloc MiB',rows[0]['parameters'],rows[0]['trainable'],
              round(sum(a['seconds'] for a in rows),2), round(max(a['vram_alloc_mib'] for a in rows),2))


if __name__ == '__main__': main()
