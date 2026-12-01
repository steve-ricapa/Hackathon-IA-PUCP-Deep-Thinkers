"""Deterministic contemporaneous targets and fixed topological partition."""
import numpy as np
from train.agent_a.round34.phase import exact_index
from .circular import speed,turn,sector,CALM


def tiles(shape):
    y=np.minimum(3,np.arange(shape[0])*4//shape[0]); x=np.minimum(2,np.arange(shape[1])*3//shape[1]);
    return y[:,None]*3+x


def reduce(a,m):
    return np.stack([a[:,m==j].mean(1) for j in range(int(m.max())+1)],axis=1)


def labels(t,v,m=None,threshold=60.):
    p=exact_index(t,t,3); ok=p>=0; old=v[np.maximum(p,0)]
    shape=(-1,)+(1,)*(v.ndim-2); available=ok.reshape(shape)&np.ones(v.shape[:-1],bool)
    good=available&(speed(v)>=CALM)&(speed(old)>=CALM)
    ang=turn(old,v); mag=np.abs(ang); event=good&(mag>=threshold)
    if m is not None:
        cell=event
        v,old=reduce(v,m),reduce(old,m); area=reduce(cell.astype(float),m)
        available=ok[:,None]&np.ones(v.shape[:-1],bool); good=available&(speed(v)>=CALM)&(speed(old)>=CALM)
        ang=turn(old,v); mag=np.abs(ang); event=good&(mag>=threshold)&(area>=.25)
    cat=np.digitize(mag,[30,60,120]); cat=np.where(good,cat,4)
    if m is not None: cat=np.where(good&~event,np.minimum(cat,1),cat)
    return dict(event=event,rotclass=cat,angle=np.where(good,ang,np.nan),sense=np.sign(ang).astype(int),good=good,
                available=available,vector=v,sector4=sector(v,4),sector8=sector(v,8),speed=speed(v),ds=speed(v)-speed(old))


def lookup(t,x,lag):
    p=exact_index(t,t,lag); ok=p>=0
    return x[np.where(ok,p,np.arange(len(t)))],ok
