"""One-parameter OOF integration, fitting the benefit direction, not error magnitude."""
import numpy as np

from .diagnostics import UV


def blend_fit(base,pred,y):
    d=(pred[...,2:]-base[...,2:])/UV; r=(y[...,2:]-base[...,2:])/UV
    return float(np.clip(np.sum(d*r)/max(np.sum(d*d)*1.15,1e-15),0,1))


def blend(base,pred,weight):
    if weight==0: return base.copy()
    z=base.astype(float,copy=True); z[...,2:]+=weight*(pred[...,2:]-base[...,2:]); return z
