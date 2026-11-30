"""Direction is the direction towards which a vector points, EN components."""
import numpy as np

CALM = .3


def speed(v):
    return np.hypot(v[...,0],v[...,1])


def turn(a,b):
    """Signed degrees, positive counterclockwise from east toward north."""
    return np.rad2deg(np.arctan2(a[...,0]*b[...,1]-a[...,1]*b[...,0],np.sum(a*b,-1)))


def unit(x):
    return x / np.maximum(speed(x)[...,None],1e-15)


def sector(x,k):
    """Sector 0 centered on east; index k denotes calm."""
    a=np.arctan2(x[...,1],x[...,0]); w=2*np.pi/k
    return np.where(speed(x)<CALM,k,np.floor((a+w/2)/w).astype(int)%k)


def polar_oracles(b,y):
    sb,sy=speed(b),speed(y)
    d=np.where((sy>=CALM)[...,None],sb[...,None]*unit(y),b)
    a=np.where((sb>=CALM)[...,None],sy[...,None]*unit(b),b)
    return d,a


def expectation(prob, vectors):
    """No unit renormalization; opposing states can cancel exactly."""
    return np.sum(prob[...,None]*vectors,axis=-2)
