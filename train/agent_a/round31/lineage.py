"""Refit the original R7-B candidates into an isolated private directory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from train.agent_a.round27.baseline import CUTS, DEV, load_prefix, read, sha, write
from train.agent_a.round28 import baseline as r28
from train.shared.data import split_indices

ROOT = Path('.private/experiments/round31')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    tick = perf_counter()
    d = load_prefix()
    ref = ROOT/'r7-refit.json'
    rows = {}
    for k in DEV:
        tr, va = split_indices(d.times, *CUTS[k])
        historical, meta = r28.cached_r7(k, r28.fold(d, CUTS[k]))
        if args.audit and not (ROOT/'r7'/k/'models.json').is_file():
            raise FileNotFoundError(k)
        old_root = r28.ROOT
        try:
            r28.ROOT = ROOT
            predictions, fresh = r28.fit_r7(d, k, tr, va)
        finally:
            r28.ROOT = old_root
        rows[k] = {name: dict(max_abs=float(np.max(np.abs(p-historical[name]))),
                              fit_choice=fresh['models'][name]['choice'],
                              archived_choice=meta['models'][name]['selection'])
                   for name, p in predictions.items()}
        print(k, 'max abs', max(v['max_abs'] for v in rows[k].values()), flush=True)
    summary = dict(legacy_sha=sha(r28.legacy_models()[1]), cuts=rows)
    if args.audit:
        assert summary == read(ref)
    else:
        write(ref, summary)
    print('R7 verification seconds', round(perf_counter()-tick, 2), flush=True)


if __name__ == '__main__':
    main()
