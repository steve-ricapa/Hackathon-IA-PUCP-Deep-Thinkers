"""Conservative R16 projection expressed in orthonormal Euclidean coordinates."""
from dataclasses import replace

import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S
from train.agent_a.round27.diagnostics import budget as r27_budget


def budget(bank):
    # R27's budget sums the input dtype before comparing with the float64 D/P.
    # R28 forecasts are historical float32; promote before subtraction/sum.
    return r27_budget({k:replace(b,base=b.base.astype('float64')) for k,b in bank.items()})


class Coarse:
    def __init__(self,static,km):
        self.grid=Grid(static,km); self.qy,ry=np.linalg.qr(self.grid.py); self.qx,rx=np.linalg.qr(self.grid.px)
        self.dy=ry@self.grid.dy; self.dx=rx@self.grid.dx; self.shape=(*self.grid.shape,2)

    def encode(self,uv):
        z=Grid.apply(self.dy,self.dx,uv/S[2:]); return z.reshape(len(z),-1)

    def expand(self,z): return Grid.apply(self.qy,self.qx,z.reshape(len(z),*self.shape))

    def check(self,uv):
        a=uv/S[2:]; c,f=self.grid.parts(a); p=self.expand(self.encode(uv))
        np.testing.assert_allclose(c,p,atol=1e-12,rtol=1e-12); np.testing.assert_allclose(self.grid.down(f),0.,atol=1e-12)
        np.testing.assert_allclose(np.square(p).sum(),np.square(self.encode(uv)).sum(),rtol=1e-12)
        np.testing.assert_allclose(self.grid.down(c),self.grid.down(a),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(c+f,a,atol=1e-12)
