"""Modelo de downscaling: residuo sobre (GFS interpolado + sesgo por píxel y hora),
con U-Net chica en la grilla de 3 km, contexto del GFS completo y relieve."""
import numpy as np
import copy
import torch, torch.nn as nn, torch.nn.functional as F
from modelo.common import DEN, interp, interp_weights, hours, score, windows, smooth_time


def terrain_maps(dem):
    dem = dem.astype(np.float32)
    gy, gx = np.gradient(dem, 3000.0)                      # m/m, celdas de 3 km
    slope = np.hypot(gx, gy)
    asp = np.arctan2(gx, gy)
    k = 9; p = k // 2; ap = np.pad(dem, p, mode='edge')
    smooth = sum(ap[i:i + dem.shape[0], j:j + dem.shape[1]] for i in range(k) for j in range(k)) / k ** 2
    maps = np.stack([dem, slope, np.sin(asp) * slope, np.cos(asp) * slope, dem - smooth])
    return ((maps - maps.mean((1, 2), keepdims=True)) / maps.std((1, 2), keepdims=True)).astype(np.float32)


class Stats:
    """Todo lo que se ajusta con el train y se necesita en inferencia (se guarda con los pesos)."""
    def __init__(self, X, Y, t, st):
        w = interp_weights(st); I = interp(X, w); h = hours(t)
        self.bias = np.stack([(Y - I)[h == k].mean(0) for k in range(24)]).astype(np.float32)  # (24,70,35,4)
        self.x_mu = X.mean((0, 1, 2)).astype(np.float32); self.x_sd = X.std((0, 1, 2)).astype(np.float32)
        self.terrain = terrain_maps(st['dem'])

    def state(self):
        return dict(bias=self.bias, x_mu=self.x_mu, x_sd=self.x_sd, terrain=self.terrain)


def _box(a, k):
    p = k // 2; ap = np.pad(a, p, mode='edge')
    return sum(ap[i:i + a.shape[0], j:j + a.shape[1]] for i in range(k) for j in range(k)) / k ** 2


def terrain_maps2(st):
    """Terreno extendido: los 5 mapas de siempre + laplaciano (valle/cumbre), elevación relativa a 51 km,
    y latitud/longitud normalizadas. Todo sale de static.npz (data oficial)."""
    dem = st['dem'].astype(np.float32)
    lap = _box(dem, 3) - dem                                   # > 0 en valles, < 0 en cumbres
    rel51 = dem - _box(dem, 17)
    LAT, LON = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
    extra = np.stack([lap, rel51, LAT, LON]).astype(np.float32)
    extra = (extra - extra.mean((1, 2), keepdims=True)) / extra.std((1, 2), keepdims=True)
    return np.concatenate([terrain_maps(dem), extra]).astype(np.float32)


class SE(nn.Module):
    """Squeeze-and-Excitation: re-pesa canales con un resumen global del mapa."""
    def __init__(self, c, r=8):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(c, max(c // r, 8)), nn.GELU(), nn.Linear(max(c // r, 8), c), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x.mean((2, 3)))[..., None, None]


def conv(i, o, se=False):
    layers = [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
              nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU()]
    if se:
        layers.append(SE(o))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, st, stats, w=48, lags=3, drop=0.0, tidx=-1, terr=1, se=False):
        super().__init__()
        self.tidx = tidx                      # posición de la hora t dentro de la ventana
        for k, v in stats.state().items():
            self.register_buffer(k, torch.tensor(v), persistent=True)
        if terr == 2:
            self.terrain = torch.tensor(terrain_maps2(st))
        wts = interp_weights(st)
        self.wts = wts
        # coordenadas WRF dentro de la grilla GFS para grid_sample (contexto aprendido)
        glat, glon = st['gfs_lats'], st['gfs_lons']
        LAT, LON = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        self.register_buffer('grid', torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32), persistent=False)
        cin = lags * 4 + 2
        self.ctx = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
        c0 = lags * 4 + 4 + 2 + self.terrain.shape[0] + 32   # GFS interp (lags) + base + hora + relieve + contexto
        self.loc = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.e1 = conv(c0 + 8, w, se); self.e2 = conv(w, 2 * w, se); self.e3 = conv(2 * w, 4 * w, se)
        self.u2 = conv(4 * w + 2 * w, 2 * w, se); self.u1 = conv(2 * w + w, w, se)
        self.drop = nn.Dropout2d(drop)
        self.out = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer('den', torch.tensor(DEN))

    def base(self, Ilast, h):
        return Ilast + self.bias[h]                               # (B,70,35,4) unidades físicas

    def forward(self, xw, Iw, h):
        """xw: (B,L,17,13,4) GFS crudo; Iw: (B,L,70,35,4) GFS interpolado; h: (B,) hora UTC (long)."""
        B, L = xw.shape[:2]
        mu, sd = self.x_mu, self.x_sd
        ang = 2 * np.pi * h.float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        xc = ((xw - mu) / sd).permute(0, 1, 4, 2, 3).reshape(B, L * 4, 17, 13)
        c = self.ctx(torch.cat([xc, hh.expand(B, 2, 17, 13)], 1))
        c = F.grid_sample(c, self.grid.expand(B, -1, -1, -1), align_corners=True)     # (B,32,70,35)
        base = self.base(Iw[:, self.tidx], h)
        fi = ((Iw - mu) / sd).permute(0, 1, 4, 2, 3).reshape(B, L * 4, 70, 35)
        fb = ((base - mu) / sd).permute(0, 3, 1, 2)
        f = torch.cat([fi, fb, hh.expand(B, 2, 70, 35), self.terrain[None].expand(B, -1, -1, -1), c,
                       self.loc.expand(B, -1, -1, -1)], 1)
        f = F.pad(f, (0, 1, 0, 2), mode='replicate')            # 72x36 para 2 poolings
        a = self.e1(f); b = self.e2(F.avg_pool2d(a, 2)); d = self.e3(F.avg_pool2d(b, 2))
        u = self.u2(torch.cat([F.interpolate(d, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
        u = self.u1(torch.cat([F.interpolate(u, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1))
        r = self.out(self.drop(u))[..., :70, :35].permute(0, 2, 3, 1)       # residuo en unidades de DEN
        return base + r * self.den


class StarterNet(nn.Module):
    """CNN tipo starter (anomalía sobre climatología horaria). Misma interfaz que Net."""
    def __init__(self, st, stats, Ytr_clim, anom_sd, w=64, lags=3):
        super().__init__()
        self.register_buffer('x_mu', torch.tensor(stats.x_mu)); self.register_buffer('x_sd', torch.tensor(stats.x_sd))
        self.register_buffer('clim', torch.tensor(Ytr_clim)); self.register_buffer('asd', torch.tensor(anom_sd))
        dem = st['dem']
        self.register_buffer('dem', torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32)[None, None])
        glat, glon = st['gfs_lats'], st['gfs_lons']
        LAT, LON = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        self.register_buffer('grid', torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32), persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(lags * 4 + 2, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, 4, 1))

    def anomaly(self, xw, h):
        B = xw.shape[0]
        x = ((xw - self.x_mu) / self.x_sd).permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ang = 2 * np.pi * h.float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = F.grid_sample(self.enc(torch.cat([x, hh], 1)), self.grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)

    def forward(self, xw, Iw, h):
        return self.clim[h] + self.anomaly(xw, h) * self.asd


# ---------------------------------------------------------------------------
# Entrenamiento, ensamble, guardado y carga (los usa el notebook y la app)
# ---------------------------------------------------------------------------
def climatology(Y, t):
    h = hours(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)]).astype(np.float32)


class _S:  # contenedor de estadísticas reconstruido desde un dict
    def __init__(self, d): self.__dict__.update(d)
    def state(self): return {k: self.__dict__[k] for k in ('bias', 'x_mu', 'x_sd', 'terrain')}


def build(kind, st, stats, clim, asd, cfg):
    L = cfg.get('lags', 3)
    if kind == 'unet':
        return Net(st, stats, w=cfg.get('width', 48), drop=cfg.get('drop', 0.1), lags=L, tidx=cfg.get('tidx', -1),
                   terr=cfg.get('terr', 1), se=cfg.get('se', False))
    return StarterNet(st, stats, clim, asd, w=cfg.get('width', 64), lags=L)


def fit(kind, seed, W, IW, Y, h, st, stats, clim, asd, cfg, device='cpu', log=print, val=None, wts=None):
    """Entrena un miembro del ensamble. val=(Wv, IWv, Yv, tv) opcional para monitorear.
    wts: pesos por hora (p. ej. más peso a lo reciente); si se dan, cada época se muestrea con esos pesos."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = build(kind, st, stats, clim, asd, cfg).to(device)
    epochs, bs, lr = cfg['epochs'], cfg.get('bs', 32), cfg.get('lr', 2e-3)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=cfg.get('wd', 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(W) / bs)),
                                                pct_start=cfg.get('pct', 0.3))
    den = torch.tensor(DEN, device=device); dt = lambda z: torch.from_numpy(np.ascontiguousarray(z)).to(device)
    lw = torch.tensor(cfg.get('lw', (1, 1, 1, 1)), dtype=torch.float32, device=device)   # peso de RH, T, U, V
    ema_d = cfg.get('ema')                       # p. ej. 0.995: promedio exponencial de los pesos (más estable)
    ema = None
    if ema_d:
        ema = copy.deepcopy(m)
        for p in ema.parameters(): p.requires_grad_(False)
    for ep in range(epochs):
        m.train(); tot = 0.0
        idx = rng.permutation(len(W)) if wts is None else rng.choice(len(W), len(W), p=wts / wts.sum())
        for s in range(0, len(idx), bs):
            b = np.sort(idx[s:s + bs]); xb, ib, yb, hb = dt(W[b]), dt(IW[b]), dt(Y[b]), dt(h[b]).long()
            if kind == 'unet':
                e = (((m(xb, ib, hb) - yb) / den) ** 2).mean((0, 1, 2))     # MSE normalizado por variable
                if cfg.get('loss') == 'rmse':
                    e = torch.sqrt(e + 1e-8)                                  # igual a la métrica (promedio de RMSE)
                loss = (e * lw).sum() / lw.sum()
            else:
                loss = F.mse_loss(m.anomaly(xb, hb), (yb - m.clim[hb]) / m.asd)   # pérdida del starter
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
            if ema is not None:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), m.parameters()): pe.mul_(ema_d).add_(p.detach(), alpha=1 - ema_d)
        msg = f'{kind} seed {seed} · época {ep + 1}/{epochs} · loss {tot / len(W):.4f}'
        if val is not None and (ep + 1) % 4 == 0 or val is not None and ep + 1 == epochs:
            msg += f' · val {score(predict([m], *val[:2], hours(val[3]), device), val[2], val[3])[0]:.4f}'
        log(msg)
    return (ema if ema is not None else m).cpu().eval()


def predict(models, W, IW, h, device='cpu', bs=64):
    """Promedio del ensamble. W: (N,3,17,13,4), IW: (N,3,70,35,4), h: horas UTC."""
    out = np.zeros((len(W), 70, 35, 4), np.float64)
    for m in models:
        m = m.to(device).eval()
        with torch.no_grad():
            for s in range(0, len(W), bs):
                out[s:s + bs] += m(torch.from_numpy(np.ascontiguousarray(W[s:s + bs])).to(device),
                                   torch.from_numpy(np.ascontiguousarray(IW[s:s + bs])).to(device),
                                   torch.from_numpy(np.asarray(h[s:s + bs])).long().to(device)).cpu().numpy()
        m.cpu()
    return (out / len(models)).astype(np.float32)


def predict_hours(models, X, times, st, device='cpu'):
    """Predice desde el GFS horario crudo (N,17,13,4). Cada modelo usa su propia ventana de horas.
    Un modelo especialista (vmask) solo aporta a sus variables. Si el ensamble trae suavizado temporal, se aplica."""
    times = np.asarray(times).astype(str); wts = interp_weights(st); h = hours(times)
    out = np.zeros((len(X), 70, 35, 4), np.float64); cnt = np.zeros(4); cache = {}
    for m in models:
        off = tuple(getattr(m, 'offsets', (-2, -1, 0)))
        if off not in cache:
            W = windows(np.asarray(X, np.float32), times, off); cache = {off: (W, interp(W, wts))}
        mask = np.asarray(getattr(m, 'vmask', (1, 1, 1, 1)), np.float64)
        out += predict([m], *cache[off], h, device) * mask; cnt += mask
    P = (out / cnt).astype(np.float32)
    return smooth_time(P, times, getattr(models[0], 'smooth', None))


def save_ensemble(path, members, stats, clim, asd, offsets=(-2, -1, 0), smooth=None):
    torch.save(dict(offsets=list(offsets), smooth=smooth, stats={k: torch.tensor(v) for k, v in stats.state().items()},
                    clim=torch.tensor(clim), asd=torch.tensor(asd),
                    members=[dict(kind=k, cfg={c: v for c, v in cfg.items() if c in ('width', 'drop', 'lags', 'tidx', 'offsets', 'vmask', 'terr', 'se')},
                                  state=_half(m)) for k, cfg, m in members]), path)


def _half(m):
    """Pesos entrenables en float16 (la mitad de tamaño); los buffers (estadísticas) quedan en float32."""
    params = set(dict(m.named_parameters()))
    return {k: (v.half() if k in params and v.is_floating_point() else v) for k, v in m.state_dict().items()}


def load_ensemble(path, st):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    stats = _S({k: v.numpy() for k, v in ck['stats'].items()})
    models = []
    for mem in ck['members']:
        m = build(mem['kind'], st, stats, ck['clim'].numpy(), ck['asd'].numpy(), mem['cfg'])
        m.load_state_dict(mem['state']); m.offsets = tuple(mem['cfg'].get('offsets', ck.get('offsets', (-2, -1, 0))))
        m.vmask = tuple(mem['cfg'].get('vmask', (1, 1, 1, 1))); m.smooth = ck.get('smooth'); models.append(m.eval())
    return models
