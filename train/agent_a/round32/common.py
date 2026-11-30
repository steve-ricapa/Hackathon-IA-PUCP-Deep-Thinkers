"""Early-only evaluation harness; no historical candidate evaluation path."""
from pathlib import Path

import numpy as np

from train.agent_a.round27.baseline import array_hash, load_prefix, read, sha
from train.agent_a.round28.baseline import CONTROL, ROOT as BASE, path_for
from train.agent_a.round29.evaluate import metric, official
from train.agent_a.round31.pilot import setup

ROOT = Path('.private/experiments/round32')
CUTS = ('E0', 'E1')


def inputs():
    d = load_prefix()
    manifest = read(BASE/'base.json')
    assert manifest['control'] == CONTROL
    assert array_hash(d.times.asi8, d.x, d.y, *(d.static[k] for k in sorted(d.static))) == manifest['prefix_sha256']
    stop = setup(d, 'E1')[2][-1]+1
    return type(d)(d.x[:stop], d.y[:stop], d.times[:stop], d.static), manifest


def reference(d, cut, manifest):
    _, va, block, *_ = setup(d, cut)
    path = path_for(cut)
    assert sha(path) == manifest['files'][cut]
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['time'], d.times[block].asi8)
        return z['r17'][va-block[0]]


def summarize(parts):
    return metric(np.concatenate(parts))


def evaluate(p, y):
    assert p.shape == y.shape and np.isfinite(p).all()
    p = p.copy()
    p[..., 0] = p[..., 0].clip(0, 100)
    return official(p, y)
