"""Small OOF calibration, with an inference API that does not take WRF."""
import numpy as np

from .data import S


def fit(delta,residual,form,regularization=.25):
    x=(delta/S[2:]).reshape(-1,2); y=(residual/S[2:]).reshape(-1,2)
    c=x.T@x; v=x.T@y
    if form=='scalar': return np.eye(2)*(np.trace(v)/max((1+regularization)*np.trace(c),1e-10))
    if form=='diag': return np.diag(v.diagonal()/np.maximum((1+regularization)*c.diagonal(),1e-10))
    if form!='matrix': raise ValueError(form)
    return np.linalg.solve(c+np.eye(2)*max(regularization*np.trace(c)/2,1e-10),v)


def apply(base,delta,coef):
    if not np.any(coef): return base.copy()
    return base+(delta/S[2:])@coef*S[2:]


def fit_features(features,residual,regularization=.25):
    """Per-component joint controls; equal penalty per standardized feature."""
    a=np.stack(features,-1).reshape(-1,2,len(features))/S[None,2:,None]
    y=residual.reshape(-1,2)/S[2:]
    coefficients=[]
    for j in range(2):
        v=a[:,j]; scale=np.sqrt(np.mean(v*v,axis=0)).clip(.00001)
        x=v/scale; gram=x.T@x/len(x); rhs=x.T@y[:,j]/len(x)
        coefficients.append(np.linalg.solve(gram+regularization*np.eye(len(features)),rhs)/scale)
    return np.stack(coefficients)
