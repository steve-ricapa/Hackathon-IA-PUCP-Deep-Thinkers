"""U-Net de la parte A (Jean Piero), igual que en train/submission_notebook.ipynb.
La única diferencia: la malla WRF→GFS y el relieve van dentro del módulo (buffers que no se guardan
en los pesos), en vez de ser variables globales del notebook."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _relieve(st, LAT, LON):
    z = st['dem'].astype(np.float64); gy_, gx_ = np.gradient(z, 3000.); lap = np.gradient(gy_, axis=0) + np.gradient(gx_, axis=1)
    def caja(a, k):
        p = np.pad(a, k, mode='edge'); c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0))), 0), 1); w = 2*k + 1
        return (c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]) / w**2
    f = [z, gx_, gy_, lap, z - caja(z, 2), z - caja(z, 6), np.hypot(gx_, gy_), LAT, LON]     # pendientes, curvatura, TPI a 2 escalas
    return np.stack([(a - a.mean()) / a.std() for a in f]).astype(np.float32)


def cod_hora(h): a = h.float() * 2 * math.pi / 24; return torch.stack([a.sin(), a.cos(), (2*a).sin(), (2*a).cos()], 1)
def conv(i, o, k=3): return nn.Conv2d(i, o, k, padding=k // 2)
def mapa(e, s): return e[..., None, None].expand(-1, -1, *s)


class FiLM(nn.Module):
    def __init__(s, c):
        super().__init__(); s.m = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 2*c)); nn.init.zeros_(s.m[-1].weight); nn.init.zeros_(s.m[-1].bias)
    def forward(s, x, e): a, b = s.m(e).chunk(2, 1); return x * (1 + a[..., None, None]) + b[..., None, None]


class Bloque(nn.Module):
    def __init__(s, i, o, film=False, drop=0.):
        super().__init__(); s.a, s.b = conv(i, o), conv(o, o); s.n1, s.n2 = nn.GroupNorm(8, o), nn.GroupNorm(8, o)
        s.f = FiLM(o) if film else None; s.sk = nn.Conv2d(i, o, 1) if i != o else nn.Identity(); s.d = nn.Dropout2d(drop)
    def forward(s, x, e=None):
        y = F.gelu(s.n1(s.a(x)))
        if s.f is not None: y = s.f(y, e)
        return F.gelu(s.n2(s.b(s.d(y)))) + s.sk(x)


class UNet(nn.Module):
    def __init__(s, st, L, w=32, film=False, drop=.1, dev='cpu'):
        super().__init__(); c = 4*L + 4 + 9 + 8
        glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
        LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        s.register_buffer('MALLA', torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32), persistent=False)
        s.register_buffer('TERR', torch.tensor(_relieve(st, LAT, LON))[None], persistent=False)
        s.st = nn.Parameter(torch.zeros(1, 8, 70, 35))                                  # ajuste aprendido por píxel
        s.e1, s.e2, s.e3, s.mid = Bloque(c, w, film, drop), Bloque(w, 2*w, film, drop), Bloque(2*w, 4*w, film, drop), Bloque(4*w, 4*w, film, drop)
        s.d2 = nn.ModuleList([Bloque(6*w, 2*w, film, drop)]); s.d1 = nn.ModuleList([Bloque(3*w, w, film, drop)]); s.o = nn.ModuleList([nn.Conv2d(w, 4, 1)])

    def forward(s, x, h):
        B = len(x); e = cod_hora(h)
        u = F.grid_sample(x.flatten(1, 2), s.MALLA.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([u, mapa(e, (70, 35)), s.TERR.expand(B, -1, -1, -1), s.st.expand(B, -1, -1, -1)], 1)
        a = s.e1(F.pad(f, (2, 3, 1, 1), mode='replicate'), e); b = s.e2(F.max_pool2d(a, 2), e); c = s.mid(s.e3(F.max_pool2d(b, 2), e), e)
        y = s.d2[0](torch.cat([F.interpolate(c, size=b.shape[-2:], mode='bilinear'), b], 1), e)
        return s.o[0](s.d1[0](torch.cat([F.interpolate(y, size=a.shape[-2:], mode='bilinear'), a], 1), e))[..., 1:71, 2:37]
