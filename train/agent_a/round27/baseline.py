"""Read only the permitted array prefix, replay R26/R17, and certify common support."""
import argparse
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.lib.format import read_array_header_1_0, read_magic

from train.agent_a.round8.eval import compare, stats
from train.agent_a.round8.protocol import read, sha, write
from train.shared.data import CHANNELS, Dataset, split_indices
from train.shared.metrics import OFFICIAL_SCALE as S, score_mask

ROOT = Path('.private/experiments/round27')
CUTS = {'P0': ('2024-03-24', '2024-04-07'), 'E0': ('2024-04-07', '2024-04-21'),
        'E1': ('2024-04-21', '2024-05-05'), 'C0': ('2024-05-05', '2024-05-19'),
        'C1': ('2024-05-19', '2024-06-02'), 'C2': ('2024-06-02', '2024-06-16')}
DEV = ('C0', 'C1', 'C2')
CONTROL = 'CONTROL_R27_PARTIAL'
NS = 3_600_000_000_000


@dataclass(frozen=True)
class EvalBatch:
    times: pd.DatetimeIndex
    y: np.ndarray
    base: np.ndarray
    gfs: np.ndarray
    static: dict
    bounds: tuple

    @property
    def fold(self):
        return self.times, self.y, None, self.static, self.bounds

    @property
    def hours(self):
        return self.times.asi8 // NS

    def slice(self, positions):
        return replace(self, **{k: getattr(self, k)[positions] for k in ('times', 'y', 'base', 'gfs')})


def steps(hours):
    h = np.asarray(hours)
    dt = np.diff(h, prepend=h[0]-1)
    if np.any(dt <= 0) or np.any(dt != dt.astype(int)):
        raise ValueError('Expected increasing exact UTC hours')
    return dt.astype(int)


def load_prefix(root=Path('data')):
    # Audited official row count through 2024-06-15, inclusive. No suffix X/Y materialization.
    n = 2599
    with ZipFile(root/'train.npz') as archive:
        def arr(key, shape, dtype):
            with archive.open(f'{key}.npy') as f:
                if read_magic(f) != (1, 0):
                    raise ValueError('Unexpected NPY header version')
                full, fortran, typ = read_array_header_1_0(f)
                if full != (2935, *shape) or fortran or typ != np.dtype(dtype):
                    raise ValueError(f'Unexpected schema: {key}')
                count = n*int(np.prod(shape)); raw = f.read(count*typ.itemsize)
                return np.frombuffer(raw, dtype=typ, count=count).reshape(n, *shape)

        t = pd.to_datetime(arr('times', (), '<U10'), format='%Y%m%d%H', utc=True)
        if str(t[-1]) != '2024-06-15 23:00:00+00:00' or t.has_duplicates or not t.is_monotonic_increasing:
            raise ValueError('Unexpected official prefix calendar')
        x, y = arr('X', (17, 13, 4), '<f4'), arr('Y', (70, 35, 4), '<f4')
    with np.load(root/'static.npz', allow_pickle=False) as f:
        s = dict(f)
    assert tuple(s['vars']) == CHANNELS
    for k, size, direction in [('gfs_lats',17,-1), ('gfs_lons',13,1), ('wrf_lats',70,1), ('wrf_lons',35,1)]:
        assert s[k].shape == (size,) and (direction*np.diff(s[k]) > 0).all()
    assert s['dem'].shape == (70,35) and all(np.isfinite(a).all() for a in (x,y,s['dem']))
    return Dataset(x, y, t, s)


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        b = np.ascontiguousarray(a); h.update(repr((b.shape,b.dtype.str)).encode()); h.update(memoryview(b).cast('B'))
    return h.hexdigest()


def rebuild(d):
    import torch
    from train.agent_a.round6.competitive import local_design, residual_fit, residual_predict
    from train.agent_a.round6.integrate import fold, WORKTREE, checked
    from train.agent_a.round9.data import spacing
    from train.agent_a.round10.run import ROOT as R10
    from train.agent_a.round18.run import reference
    from train.agent_a.round26.r3 import recipe, replay
    from train.shared.preprocess import temporal_windows

    torch.set_num_threads(2)
    rows = replay(d, recipe()[0]); folds = {k: fold(d,b) for k,b in CUTS.items()}
    c = SimpleNamespace(folds=folds,c=SimpleNamespace(d=d,dist=spacing(d.static)),
                        state=read(R10/'research_state.json'))
    w,_ = temporal_windows(d.x,d.times); h = d.times.hour.to_numpy(); prior = []; bank = {}; r17 = {}; r14 = {}
    for k,b in CUTS.items():
        f = folds[k]; _,i = split_indices(d.times,*b); q = rows[k]['field'].copy()
        assert rows[k]['source'] == list(CUTS)[:len(prior)]
        if prior:
            j = np.concatenate([a for _,a in prior]); assert d.times[j[-1]] < d.times[i[0]]
            state = residual_fit(local_design(w[j],h[j],d.static), np.concatenate([d.y[a,...,2:]-rows[jj]['field'][...,2:] for jj,a in prior]))
            q[...,2:] += .25*residual_predict(w[i],h[i],d.static,state)
        prior.append((k,i))
        if k != 'P0':
            from train.agent_a.round16.common import ref as r14_ref
            # R14 is only a historical anchor; the H2 comparator stays the partial R27 baseline.
            r14[k] = r14_ref(c,k); r17[k] = reference(c,k)
        if k in DEV:
            p4 = checked([WORKTREE/f'round4/agent_b/runs/oof-0.25/{k}/predictions.npz'],f)[0]
            q = r17[k]+np.array([.5,.5,.375,.375])*(q.astype('float64')-p4)
        elif k in ('E0','E1'):
            q = r17[k].copy()
        np.clip(q[...,0],0,100,out=q[...,0]); bank[k] = EvalBatch(d.times[i],d.y[i],q,d.x[i],d.static,b)
    checks(bank,r17)
    return bank,r17,r14


def bank_stats(bank, keys=DEV):
    return {k:stats(bank[k].base,bank[k].fold) for k in keys}


def checks(bank,r17):
    own=bank_stats(bank); old={k:stats(r17[k],bank[k].fold) for k in DEV}
    scores=[compare(a,a)['pooled']['official'] for a in (own,old)]
    np.testing.assert_allclose(scores,[.49441011112484945,.4957466450488901],atol=1e-10,rtol=0)
    assert [sum(r['hours'] for r in v) for v in own.values()] == [111,104,112]


def load_bank(refresh=False):
    d=load_prefix(); dest=ROOT/'control.npz'; manifest=ROOT/'control.json'
    prefix=array_hash(d.times.asi8,d.x,d.y,*(d.static[k] for k in sorted(d.static)))
    if not manifest.exists():
        if refresh: raise FileNotFoundError('Run baseline generation before audit')
        tick=perf_counter(); bank,hist,r14=rebuild(d); ROOT.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,**{k:b.base for k,b in bank.items()},**{f'R17_{k}':p for k,p in hist.items()},**{f'R14_{k}':p for k,p in r14.items()})
        dest.with_suffix('.tmp').replace(dest)
        from .evaluate import provenance
        write(manifest,dict(**provenance('CONTROL'),prefix_sha256=prefix,sha256=sha(dest),seconds=perf_counter()-tick,
                            bounds=CUTS,expected=[.49441011112484945,.4957466450488901],
                            inputs={str(p):sha(p) for p in (ROOT.parent/'round26').glob('r3/*/raw.json')}))
        return bank,hist,r14,prefix
    row=read(manifest); assert row['prefix_sha256']==prefix and row['sha256']==sha(dest)
    with np.load(dest,allow_pickle=False) as z:
        bank={}; hist={}; r14={}
        for k,b in CUTS.items():
            _,i=split_indices(d.times,*b); bank[k]=EvalBatch(d.times[i],d.y[i],z[k],d.x[i],d.static,b)
            if k!='P0': hist[k]=z[f'R17_{k}']; r14[k]=z[f'R14_{k}']
    if refresh:
        ref,h,h14=rebuild(d)
        for k in bank:
            np.testing.assert_allclose(ref[k].base,bank[k].base,atol=1e-8,rtol=0)
        for k in hist:
            np.testing.assert_array_equal(h[k],hist[k]); np.testing.assert_array_equal(h14[k],r14[k])
    checks(bank,hist); return bank,hist,r14,prefix


def main():
    from .diagnostics import h0
    p=argparse.ArgumentParser(); p.add_argument('--audit',action='store_true'); a=p.parse_args()
    h0(*load_bank(refresh=a.audit),audit=a.audit)


if __name__ == '__main__':
    main()
