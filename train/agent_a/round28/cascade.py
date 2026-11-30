"""Explicit R10 assembly, with provenance for every prefix-local cached field."""
import numpy as np

from train.agent_a.round9.data import smooth
from train.agent_a.round10.run import ROOT as R10
from train.agent_a.round27.baseline import DEV
from train.agent_a.round8.protocol import read,sha


def r10(k,b,f,dist):
    records={}; q=b.copy()
    def manifest(name): return read(R10/'champions'/name/'FROZEN.json')
    def fetch(name,row,key='delta'):
        if 'bounds' in row: assert tuple(row['bounds'])==f[-1]
        r=row.get('artifact',row)
        from pathlib import Path
        path=Path(r['path']); assert sha(path)==r['sha256']; records[name]=r
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['times'],f[0].strftime('%Y%m%d%H')); return z[key]
    tag='development' if k in DEV else 'earlier'; wind=read(R10/'pls'/f'{tag}.json')['localpls-kernel-32']['files'][k]; native=manifest('r10-pls-native-thermo')['inputs'][k]
    for n,r,ch in [('localpls',wind,slice(2,4)),('native-thermo',native,slice(0,2))]:
        a=fetch(n,r,'prediction')[...,ch]-q[...,ch]; q[...,ch]+=.25*(a-smooth(a,dist,15))
    for n,ch in [('r10-pls-strain',slice(2,4)),('r10-pls-interior-grad-all',slice(0,2)),('r10-mkl-eof',slice(2,4)),('r10-mkl-eof-all',slice(0,2))]:
        q[...,ch]+=fetch(n,manifest(n)['inputs'][k])
    for n in ('r10-regional8','r10-regional-multiscale'):
        for i,r in enumerate(manifest(n)['inputs'][k]): q[...,2*i:2*i+2]+=fetch(f'{n}/{i}',r)
    q[...,:2]+=fetch('r10-regional-thermal',manifest('r10-regional-thermal')['inputs'][k][0]); a,b=manifest('r10-regional-balanced')['inputs'][k]
    q[...,:2]+=fetch('r10-regional-balanced/new',a)-fetch('r10-regional-balanced/old',b)
    return q,records
