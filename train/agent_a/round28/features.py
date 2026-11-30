"""Native causal feature blocks and a train-only GFS innovation map."""
import numpy as np
from scipy.linalg import eigh,solve

LAGS=(1,3,6,12)
DESIGNS=('A','AB','AC','AD','ABCD')


def lag_index(hours,lag):
    hours=np.asarray(hours); dt=np.diff(hours)
    if np.any(dt<=0): raise ValueError('Hours must increase strictly')
    old=hours-lag; index=np.searchsorted(hours,old).clip(0,len(hours)-1)
    valid=(hours[index]==old)&(index<np.arange(len(hours)))
    return np.where(valid,index,np.arange(len(hours))),valid


def innovation(x,h,stop):
    """Learn g_t from exact previous GFS using only pre-OOF targets (not WRF)."""
    idx,ok=lag_index(h,1); valid=np.flatnonzero(ok & (np.arange(len(h))<stop)); past=x[idx[valid]]; y=x[valid]; mu=past.mean(0); ym=y.mean(0)
    scale=past.std(0).clip(.05); a=(past-mu)/scale
    p=solve(a.T@a+len(a)*.15*np.eye(a.shape[1]),a.T@(y-ym),assume_a='pos')
    prediction=ym+((x[idx]-mu)/scale)@p; return np.column_stack(((x-prediction)*ok[:,None],ok))


def raw(d,bank,coarse):
    h=d.times.asi8//3_600_000_000_000; x=d.x.reshape(len(h),-1).astype('float64'); stop=d.times.get_indexer(bank['E0'].times)[0]
    climate=np.stack([x[:stop][h[:stop]%24==j].mean(0) for j in range(24)]); a=x-climate[h%24]; angle=h*np.pi/12
    past=[]
    for lag in LAGS:
        i,m=lag_index(h,lag); past.extend(((a-a[i])*m[:,None],m[:,None]))
    blocks={'A':np.column_stack((a,np.sin(angle),np.cos(angle))),
            'B':np.column_stack((*past,np.log1p(np.diff(h,prepend=h[0]-1).clip(1,72)))), 'C':innovation(a,h,stop)}
    out={}
    for k,b in bank.items():
        i=d.times.get_indexer(b.times); assert (i>=0).all()
        p=coarse.grid.down(b.base[...,2:]); u=np.concatenate((p,np.gradient(p,axis=1),np.gradient(p,axis=2)),axis=-1).reshape(len(p),-1)
        out[k]={**{n:z[i] for n,z in blocks.items()},'D':u}
    return out


def make_design(rows,design,indices,rank=64):
    """Fixed PCA budget across designs. Nothing from application rows sets state."""
    tr=np.concatenate([np.column_stack([rows[k][b][j] for b in design]) for k,j in indices]); mu=tr.mean(0); sd=tr.std(0).clip(.03); n=len(tr)
    sizes=[rows[indices[0][0]][b].shape[1] for b in design]; balance=np.repeat(np.sqrt(np.asarray(sizes)/sizes[0]),sizes)
    z=(tr-mu)/(sd*balance); ncomp=min(rank,n-1,z.shape[1]); val,u=eigh(z@z.T,subset_by_index=(n-ncomp,n-1),check_finite=False)
    good=val>max(1e-10,val[-1]*1e-11); pc=(z.T@u[:,good][:,::-1])/np.sqrt(val[good][::-1]); norm=(z@pc).std(0).clip(.05)
    state=dict(mu=mu,scale=sd*balance,pc=pc,sd=norm)
    return transform(state,tr),state


def transform(state,raw): return ((raw-state['mu'])/state['scale'])@state['pc']/state['sd']


def apply(state,rows,design): return transform(state,np.column_stack([rows[b] for b in design]))
