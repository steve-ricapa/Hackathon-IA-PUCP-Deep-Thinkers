"""Paired official scoring. Projected budgets use raw normalized outputs."""
import numpy as np

from train.agent_a.round16.operators import Grid
from train.shared.metrics import OFFICIAL_SCALE


def official(p, y):
    q = np.asarray(p, dtype='float64').copy()
    q[...,0] = q[...,0].clip(0,100)
    return np.square(q-y).sum((1,2))


def budget(grid, p, y):
    z = np.moveaxis(np.subtract(p,y,dtype='float64'),1,-1)
    c,f = grid.parts(z)
    return {k: v.sum((0,1,2)).tolist() for k,v in
            [('coarse',c*c),('fine',f*f),('cross',2*c*f),('total',z*z)]}


def metric(sse):
    z = sse.sum(0); rmse = np.sqrt(z/(2450*len(sse)))
    return dict(sse=z.tolist(), rmse=rmse.tolist(), hours=len(sse),
                score=float(1-(rmse/OFFICIAL_SCALE).mean()))


def compare(a, b, week):
    delta = lambda j: metric(a[j])['score']-metric(b[j])['score']
    one = np.ones(len(a),dtype=bool)
    return dict(delta=delta(one), delta_sse=(a-b).sum(0).tolist(),
                weeks={w:delta(week==w) for w in np.unique(week)},
                worst_exclusion=min(delta(week!=w) for w in np.unique(week)))


def fields(p): return np.moveaxis(p,1,-1)*OFFICIAL_SCALE


def evaluate(p, y, coarse, static, scales, mask, base=None, oracle=False):
    a, b = p[mask], y[mask]
    sse = official(fields(a),fields(b))
    row = dict(kind='ORACLE' if oracle else 'CAUSAL', stats=metric(sse), sse_hour=sse.tolist(),
               scales={str(k):budget(Grid(static,k),a,b) for k in scales}, integrity=coarse)
    if base is not None:
        if oracle:
            raise ValueError('Do not blend eval WRF')
        m = official(.75*base[mask]+.25*fields(a),fields(b))
        row['blend'] = dict(stats=metric(m),sse_hour=m.tolist())
    return row
