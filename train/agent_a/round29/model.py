"""R16 geometry and small, paired WRF/GFS models. Tensors are NCHW."""
import numpy as np
import torch
from torch import nn

from train.agent_a.round16.operators import Grid
from train.shared.geo import bilinear
from train.shared.metrics import OFFICIAL_SCALE


def nchw(a):
    return np.ascontiguousarray(np.moveaxis(a, -1, 1), dtype=np.float32)


def lag(hours, n, start=0):
    """Lookup exact UTC lag; do not cross an OOF source boundary when given."""
    h = np.asarray(hours)
    if n <= 0 or np.any(np.diff(h) <= 0):
        raise ValueError('Expected strictly increasing UTC hours and positive lag')
    j = np.searchsorted(h, h-n).clip(0, len(h)-1)
    ok = (h[j] == h-n) & (j >= start)
    return np.where(ok, j, np.arange(len(h))), ok


def hourly(a, h, stop):
    rows = [a[:stop][h[:stop] == k] for k in range(24)]
    if not all(len(z) for z in rows):
        raise ValueError('Incomplete 24h prefix for climatology')
    return np.stack([r.mean(0, dtype=np.float64) for r in rows]).astype('float32')


class Projection(nn.Module):
    def __init__(self, grid):
        super().__init__()
        for key in ('dy', 'dx', 'py', 'px', 'by', 'bx'):
            self.register_buffer(key, torch.tensor(getattr(grid, key), dtype=torch.float32), persistent=False)

    def down(self, a): return self.dy @ a @ self.dx.T

    def up(self, a): return self.py @ a @ self.px.T

    def linear(self, a): return self.by @ a @ self.bx.T

    def fine(self, a): return a - self.up(self.down(a))


def gfs_field(x, static):
    return nchw(bilinear(x, static)/OFFICIAL_SCALE)


def context(hours, device):
    j1, m1 = lag(hours, 1)
    j2, m2 = lag(hours, 2)
    h = np.asarray(hours % 24, dtype=np.int64)
    a = h*np.pi/12
    clock = np.stack([np.sin(a), np.cos(a), np.sin(2*a), np.cos(2*a)], 1)
    return [torch.as_tensor(v, device=device) for v in (h, j1, j2, m1, m2, clock.astype('float32'))]


def maps(v, x):
    return v[:, :, None, None].expand(-1, -1, *x.shape[-2:])


class Inputs:
    """Causal inputs and frozen prefix statistics. No eval target member exists."""
    def __init__(self, full_x, hours, static, km, state, device):
        self.op = Projection(Grid(static, km)).to(device)
        self.cx, self.cy = (torch.as_tensor(state[k], device=device) for k in ('cx', 'cy'))
        self.h, self.j1, self.j2, self.m1, self.m2, self.clock = context(hours, device)
        self.anom = torch.as_tensor(full_x, device=device)-self.cx[self.h]
        self.g = self.op.down(self.anom)
        self.cl = self.op.down(self.cy)
        self.fl = self.op.fine(self.cy)
        dem = np.array(static['dem'], dtype='float32')
        dem = (dem-dem.mean())/dem.std()
        self.dem = torch.as_tensor(dem[None, None], device=device)
        self.gdem = self.op.down(self.dem)

    def encoder_inputs(self, j):
        g = self.g[j]
        clock = torch.cat((self.clock[j], self.m1[j,None], self.m2[j,None]), 1)
        return torch.cat((g, g-self.g[self.j1[j]], g-self.g[self.j2[j]],
                          self.gdem.expand(len(j),-1,-1,-1), maps(clock,g)), 1)

    def coarse_base(self, j): return self.cl[self.h[j]]+self.g[j]

    def conditions(self, j, current):
        return torch.cat((self.dem.expand(len(j),-1,-1,-1),
                          maps(torch.cat((self.clock[j], self.m1[j,None]),1),current)), 1)

    def forecast(self, model, j, kind, coarse=None, available=None):
        old = self.j1[j]
        if coarse is None:
            c, past = self.encode(model.encoder, torch.cat((j, old))).chunk(2)
        else:
            c = coarse[j]
            if available is not None:
                if not bool((available[j] >= 0).all()):
                    raise ValueError('Missing OOF for decoder training rows')
                old = torch.where(available[old] == available[j], old, j)
            past = coarse[old]
        return self.decode(model.decoder, j, c, past, kind, old != j), c

    def encode(self, enc, j): return self.coarse_base(j)+enc(self.encoder_inputs(j))

    def decode(self, dec, j, c, past, kind, has_past=None):
        h, op = self.h[j], self.op
        lift = op.linear if kind == 'E' else op.up
        z = lift(c-self.cl[h]); trend = lift(c-past)
        if kind == 'F':
            z = z+self.anom[j]
            trend = trend+self.anom[j]-self.anom[self.j1[j]]
        cond = self.conditions(j,z)
        if has_past is not None:
            cond[:, -1] = has_past[:,None,None]
        if dec.grouped:
            inp = torch.cat(tuple(torch.cat((z[:,i:i+1],trend[:,i:i+1],cond),1) for i in range(4)),1)
        else:
            inp = torch.cat((z,trend,cond),1)
        r = dec(inp)
        return self.cy[h]+lift(c-self.cl[h])+r if kind == 'E' else op.up(c)+self.fl[h]+op.fine(r)


def conv(cin, width, groups=1):
    net = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1, groups=groups), nn.GELU(),
                         nn.Conv2d(width, width, 3, dilation=2, padding=2, groups=groups), nn.GELU(),
                         nn.Conv2d(width, 4, 1, groups=groups))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    net.grouped = groups > 1
    return net


class Model(nn.Module):
    def __init__(self, seed, separate=False):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = conv(19,16)
        self.decoder = conv(32,32,4) if separate else conv(14,16)
