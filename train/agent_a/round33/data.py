"""Independent early-only official reader. R28 is an optional cached comparator."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib.format import read_magic, read_array_header_1_0

from .windninja_cli import digest

CUTS=('2024-04-07','2024-04-21','2024-05-05')
S=np.array([25.360,2.0652,2.6776,2.0876]); R28=Path('.private/experiments/round28')


def load(root=Path('data'),labels=False):
    with ZipFile(root/'train.npz') as z:
        def prefix(key,inner,dtype,n):
            with z.open(f'{key}.npy') as f:
                if read_magic(f)!=(1,0): raise ValueError('Unexpected NPY header')
                shape,order,typ=read_array_header_1_0(f)
                if shape!=(2935,*inner) or order or typ!=np.dtype(dtype): raise ValueError('Unexpected shape')
                count=n*int(np.prod(inner)); return np.frombuffer(f.read(count*typ.itemsize),typ).reshape(n,*inner)
        # Stream timestamp records only through the known end of E1.
        with z.open('times.npy') as f:
            if read_magic(f)!=(1,0) or read_array_header_1_0(f)!=((2935,),False,np.dtype('<U10')):
                raise ValueError('Unexpected timestamp schema')
            t=[]
            for _ in range(1900):
                a=f.read(40).decode('utf-32-le')
                if not a.isascii() or not a.isdigit() or a>'2024050423': raise ValueError('Bad early timestamp')
                t.append(a)
                if a=='2024050423': break
        t=np.array([f'{a[:4]}-{a[4:6]}-{a[6:8]}T{a[8:10]}' for a in t],dtype='datetime64[h]')
        if t[-1]!=np.datetime64('2024-05-04T23') or np.any(np.diff(t).astype(int)<=0): raise ValueError(f'Unexpected early calendar ending {t[-1]}')
        x=prefix('X',(17,13,4),'<f4',len(t))
        y=prefix('Y',(70,35,4),'<f4',len(t)) if labels else None
    with np.load(root/'static.npz',allow_pickle=False) as f: s=dict(f)
    if tuple(s['vars'])!=('RH','T','U','V'): raise ValueError('Unknown channel convention')
    return t,x,y,s


def cache(t,k):
    manifest=json.loads((R28/'base.json').read_text(encoding='utf-8')); p=R28/'base'/f'E{k}.npz'
    if manifest['control']!='R28_CACHED_FORWARD' or digest(p)!=manifest['files'][f'E{k}']: raise ValueError('Unverified historical cache')
    mask=(t>=np.datetime64(CUTS[k]))&(t<np.datetime64(CUTS[k+1]))
    with np.load(p,allow_pickle=False) as f:
        np.testing.assert_array_equal(t[mask].astype('datetime64[ns]').astype('int64'),f['time'])
        return np.flatnonzero(mask),f['r17'],f['r14']
