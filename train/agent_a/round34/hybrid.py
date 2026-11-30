"""Low-capacity fits on normalized component SSE; no labels at application."""
import numpy as np

from .diagnostics import UV


def matrix(columns):
    return np.stack([(z/UV).ravel() for z in columns],axis=1)


def fit(columns, residual, shrink=.15):
    a=matrix(columns); b=(residual/UV).ravel(); cov=a.T@a
    pen=np.maximum(cov.diagonal(),max(cov.diagonal().max(),1)*1e-10)
    if shrink==0: return np.linalg.lstsq(a,b,rcond=1e-9)[0]
    return np.linalg.solve(cov+shrink*np.diag(pen),a.T@b)


def combine(columns, weights):
    return sum((d*a for d,a in zip(columns,weights)),np.zeros_like(columns[0],dtype=float))


def apply(base, delta):
    if not np.any(delta): return base.copy()
    out=base.astype(float,copy=True); out[...,2:]+=delta
    np.testing.assert_array_equal(out[...,:2],base[...,:2]); return out
