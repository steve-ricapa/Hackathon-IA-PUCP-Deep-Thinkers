"""Small explicit cycle rotations and timestamp-exact causal features."""
import numpy as np


def design(t, delta=0, derivative=False):
    a=(np.asarray(t,dtype='datetime64[h]').astype('int64')%24+delta)*np.pi/12
    if derivative:
        return np.stack((-np.sin(a),np.cos(a),-2*np.sin(2*a),2*np.cos(2*a)),-1)*np.pi/12
    return np.stack((np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)),-1)


def harmonic(t, a):
    h=design(t); x=np.column_stack((np.ones(len(t)),h)); shape=a.shape[1:]
    return np.linalg.lstsq(x,a.reshape(len(t),-1),rcond=None)[0].reshape((5,*shape))


def cycle(t,k,delta=0,derivative=False):
    return np.tensordot(design(t,delta,derivative),k[1:],axes=1)


def exact_index(t, query, lag=0):
    a=np.asarray(t,dtype='datetime64[h]'); q=np.asarray(query,dtype='datetime64[h]')-np.timedelta64(lag,'h')
    if lag<0 or not len(a) or np.any(np.isnat(a)) or np.any(np.isnat(q)) or np.any(a[1:]<=a[:-1]): raise ValueError('Invalid causal calendar')
    i=np.searchsorted(a,q); j=np.minimum(i,len(a)-1)
    return np.where(a[j]==q,j,-1)


def tendencies(t, x, lag):
    j=exact_index(t,t,lag); good=j>=0
    return np.where(good,x-x[np.maximum(j,0)],0),good


def lag_state(t, q, tau):
    """Reset at every gap, including 2 h, without imputing missing forcing."""
    if tau<=0 or not len(t) or np.any(np.diff(t).astype('timedelta64[h]').astype(int)<=0): raise ValueError('Invalid state calendar')
    out=np.empty_like(q,dtype=float); rho=np.exp(-1/tau); out[0]=q[0]
    for i,gap in enumerate(np.diff(t).astype('timedelta64[h]').astype(int),1):
        out[i]=rho*out[i-1]+(1-rho)*q[i] if gap==1 else q[i]
    return out


def phase_stats(k,ref,threshold=.15):
    out={}
    for n in (1,2):
        a,b=k[2*n-1:2*n+1]; c,d=ref[2*n-1:2*n+1]
        x,y=np.hypot(a,b),np.hypot(c,d); mask=(x>=threshold)&(y>=threshold)
        rel=np.arctan2(b*c-a*d,a*c+b*d)
        w=x*y*mask; v=np.sum(w*np.exp(1j*rel),axis=(0,1)); q=w.sum((0,1))
        out[str(24//n)]=dict(rms=np.sqrt(np.mean(x*x,(0,1))).tolist(),ref_rms=np.sqrt(np.mean(y*y,(0,1))).tolist(),
                             support=mask.sum((0,1)).tolist(),delay_hr=[float(np.angle(zz)*12/(np.pi*n)) if ww>0 else None for zz,ww in zip(v,q)],
                             resultant=[float(abs(zz)/ww) if ww>0 else None for zz,ww in zip(v,q)])
    out['mean_bias']=(k[0]-ref[0]).mean((0,1)).tolist()
    return out
