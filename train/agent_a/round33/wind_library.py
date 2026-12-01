"""Independent implementation of the published directional speed-ratio recipe."""
import numpy as np
from scipy.ndimage import convolve

from .geo import speed_dir


def response(fields,step,window,reference=5.):
    mag=np.linalg.norm(fields,axis=-1)
    if window=='input': mean=reference
    elif window=='regional': mean=mag.mean((1,2),keepdims=True)
    else:
        r=int(np.ceil(window/(2*step))); a=np.arange(-r,r+1)*step
        axis=np.abs(a)<=window/2
        square=(axis[:,None]&axis[None,:]).astype(float)
        weight=convolve(np.ones_like(mag),square[None],mode='constant')
        mean=convolve(mag,square[None],mode='constant')/weight
    return fields/np.maximum(mean,.1)[...,None] if not np.isscalar(mean) else fields/max(mean,.1)


def predict(uv,library,linear=False,sector_floor=False):
    s,d=speed_dir(uv); j,i=np.indices(s.shape); z=d*len(library)/360
    if linear:
        k=np.floor(z).astype(int); w=(z-k)[...,None]
        v=library[k%len(library),j,i]*(1-w)+library[(k+1)%len(library),j,i]*w
    else: v=library[np.floor(z+(0 if sector_floor else .5)).astype(int)%len(library),j,i]
    return v*s[...,None]
