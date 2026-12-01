"""Common-support shift diagnostics; all model inputs are GFS and frozen states."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from train.agent_a.round16.operators import Grid
from train.agent_a.round26.r3 import ROOT as R26, target, Fold
from train.agent_a.round27.baseline import CUTS, DEV, NS, S, array_hash, load_prefix, read, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal
from train.agent_a.round28.baseline import baseline, neural, fold, checked
from train.agent_a.round29.evaluate import metric, official
from train.agent_a.round29.model import hourly, nchw
from train.agent_a.round30 import causal as r30
from train.shared.geo import bilinear
from train.shared.data import split_indices

ROOT = Path('.private/experiments/round31')
MODE = 'LR-direct'  # highest historical standalone R30 direct, diagnostic only


def r30_forecast(d, k, va, digest):
    h = d.times.asi8//NS
    stop = va[-1]+1
    start, end = np.asarray(CUTS[k], dtype='datetime64[h]').astype('int64')
    tr, v, n, labels = r30.fold_indices(h, start, end)
    np.testing.assert_array_equal(v, va)
    a = r30.ROOT/'cuda'/k/f'{MODE}.pt'
    m = read(a.with_suffix('.json'))
    assert m['sha256'] == sha(a)
    assert m['provenance'] == dict(cut=k, cell=MODE[:2], mode='direct', device='cuda', seed=30,
                                   code=sha(Path(r30.__file__)), rows_sha=array_hash(h[tr], h[labels[tr]]),
                                   norm_end=int(h[n-1]), data=digest)
    x, hh = d.x[:stop], h[:stop]%24
    z = (x-x[:n].mean(0, dtype='float64'))/x[:n].std(0, dtype='float64').clip(.02)
    aligned = bilinear(x, d.static)/S
    offset = torch.from_numpy(nchw(aligned-hourly(aligned, hh, n)[hh]))
    climate = torch.from_numpy(nchw(hourly(d.y[:n]/S, hh[:n], n)))
    windows = torch.from_numpy(r30.make_windows(z, h[:stop], MODE[:2], r30.crop_mask(d.static)))
    model = r30.Net(d.static).eval()
    model.load_state_dict(torch.load(a, map_location='cpu', weights_only=True))
    with torch.no_grad():
        p = torch.cat([model(windows[j], torch.from_numpy(hh[j]))[:,0]+offset[j]+climate[hh[j]]
                       for j in r30.batches(va)])
    return np.moveaxis(p.numpy(), 1, -1)*S


def starter(d, k, times):
    r = read(R26/'r3'/k/'raw.json')['records']['A/starter_mean5']
    p = Path(r['path']); assert sha(p) == r['sha256']
    if r['source'] != 'R26 refit':
        return checked([p], target(Fold(d, k, CUTS)))[0]
    with np.load(p, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['time'], times.asi8)
        return z['prediction']


def characterize(p, y, h, grid):
    p = p.astype('float64', copy=True); p[...,0] = p[...,0].clip(0,100)
    e = p-y
    c, f = grid.parts(e/S)
    wind = lambda a: np.linalg.norm(a[...,2:], axis=-1)
    dot = (p[...,2:]*y[...,2:]).sum(-1)
    strong = (wind(y)>3)&(wind(p)>1)
    return dict(sse=official(p,y).tolist(), bias={str(j):e[h%24==j].mean((0,1,2)).tolist() for j in np.unique(h%24)},
                variance_ratio=(p.std((0,1,2))/y.std((0,1,2))).tolist(),
                angle_count=int(strong.sum()), direction_cosine=float(np.mean(dot[strong]/(wind(y)[strong]*wind(p)[strong]))) if strong.any() else None,
                regional_rmse=[np.sqrt((z*z).mean((0,1,2))).tolist() for z in np.array_split(e,3,axis=2)],
                coarse=(c*c).sum((0,1,2)).tolist(), fine=(f*f).sum((0,1,2)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    tick = perf_counter()
    d = load_prefix(); base, ref = baseline(d)
    grid = Grid(d.static,9)
    digest = array_hash(d.x,d.y,d.times.asi8,*(d.static[k] for k in sorted(d.static)))
    x = bilinear(d.x, d.static); rows = {}
    for k,b in base.items():
        tr, va = split_indices(d.times,*CUTS[k]); h = d.times.asi8//NS
        sel = h[va]%3==0; j = va[sel]; y = d.y[j].astype('float64')
        climate = hourly(d.y[:len(tr)],h[tr]%24,len(tr))[h[j]%24]
        a1 = neural(k,fold(d,CUTS[k]),len(tr))[0][0]
        all_p = dict(r28=b.base, starter=starter(d,k,b.times), a1=a1, r30=r30_forecast(d,k,va,digest))
        report = read(r30.ROOT/'cuda'/'result.json')['folds'][k]['rows'][MODE]['sse']
        np.testing.assert_allclose(official(all_p['r30'][sel],y),report,rtol=3e-5,atol=.1)
        rows[k] = dict(hours=h[j].tolist(), models={n:characterize(p[sel],y,h[j],grid) for n,p in all_p.items()},
                       gfs_mean=x[j].mean((0,1,2),dtype='float64').tolist(),
                       gfs_sd=x[j].std((0,1,2),dtype='float64').tolist(),
                       gfs_wind=np.quantile(np.linalg.norm(x[j,...,2:],axis=-1),[.1,.5,.9]).tolist(),
                       wrf_wind=np.quantile(np.linalg.norm(y[...,2:],axis=-1),[.1,.5,.9]).tolist(),
                       alignment_bias=(x[j]-y).mean((0,1,2)).tolist(),
                       anomaly_rmse=np.sqrt(np.square(y-climate).mean((0,1,2))).tolist())
        print(k, {n:round(metric(np.asarray(v['sse']))['score'],6) for n,v in rows[k]['models'].items()}, flush=True)
    panels = {name:{m:metric(np.concatenate([rows[k]['models'][m]['sse'] for k in keys]))
                    for m in next(iter(rows.values()))['models']}
              for name, keys in [('early',('E0','E1')),('history',DEV)]}
    print({k:{m:round(v['score'],6) for m,v in panel.items()} for k,panel in panels.items()}, flush=True)
    doc = dict(r28=ref['prefix_sha256'], cuts=rows, panels=panels)
    if args.audit:
        numeric_equal(doc,read(ROOT/'shift.json'))
    else:
        write(ROOT/'shift.json',doc)
        write(ROOT/'shift-cost.json',dict(seconds=perf_counter()-tick,rss_mib=peak_mib()))


if __name__ == '__main__':
    main()
