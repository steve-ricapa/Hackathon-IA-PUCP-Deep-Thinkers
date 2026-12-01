"""Historical oracle can read Y but never X; models use only the early R35 reader."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib.format import read_magic, read_array_header_1_0
from train.agent_a.round33.data import R28

CUTS={'C0':('2024-05-05','2024-05-19',111),'C1':('2024-05-19','2024-06-02',104),'C2':('2024-06-02','2024-06-16',112)}


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def historical(root=Path('data'),cache=R28):
    n=2599
    with ZipFile(root/'train.npz') as z:
        def read(key,shape,dtype):
            with z.open(key+'.npy') as f:
                if read_magic(f)!=(1,0) or read_array_header_1_0(f)!=((2935,*shape),False,np.dtype(dtype)):
                    raise ValueError(f'Unexpected {key} schema')
                count=n*int(np.prod(shape)); return np.frombuffer(f.read(count*np.dtype(dtype).itemsize),dtype,count).reshape(n,*shape)
        a=read('times',(),'<U10'); t=np.array([f'{i[:4]}-{i[4:6]}-{i[6:8]}T{i[8:]}' for i in a],dtype='datetime64[h]')
        if t[-1]!=np.datetime64('2024-06-15T23') or np.any(t[:-1]>=t[1:]): raise ValueError('Unverified C2 boundary')
        y=read('Y',(70,35,4),'<f4')
    with np.load(root/'static.npz',allow_pickle=False) as f: s=dict(f)
    if tuple(s['vars'])!=('RH','T','U','V'): raise ValueError('Unexpected channels')
    m=json.loads((cache/'base.json').read_text(encoding='utf-8')); assert m['control']=='R28_CACHED_FORWARD'
    for k,(a,e,num) in CUTS.items():
        p=cache/'base'/f'{k}.npz'; h=digest(p)
        if h!=m['files'][k]: raise ValueError(f'Unverified {k}')
        sel=(t>=np.datetime64(a))&(t<np.datetime64(e)); tt=t[sel]; keep=tt.astype(int)%3==0
        if keep.sum()!=num: raise ValueError('Unexpected score support')
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['time'],tt.astype('datetime64[ns]').astype('int64'))
            b=z['r17'][keep]
        yield k,tt[keep],b,y[sel][keep],s,h
