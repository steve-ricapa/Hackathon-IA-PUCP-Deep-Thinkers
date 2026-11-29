"""Utilidades compartidas: data, ventanas, interpolación, métrica oficial."""
import numpy as np
import pandas as pd

VARS = ['RH', 'T', 'U', 'V']
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)  # RMSE climatología (oficial)
SCORE_HOURS = {0, 3, 6, 9, 12, 15, 18, 21}


def load(root='data'):
    tr = np.load(f'{root}/train.npz'); te = np.load(f'{root}/test.npz'); st = dict(np.load(f'{root}/static.npz'))
    return (tr['X'], tr['Y'], tr['times'].astype(str), te['X'], te['times'].astype(str), st)


def hours(t):
    return np.array([int(k[-2:]) for k in t])


def scored(t):
    return np.isin(hours(t), list(SCORE_HOURS))


def windows(X, t, offsets=(-2, -1, 0)):
    """(n, len(offsets), 17, 13, 4) con las horas t+o del GFS (o<0 pasado, o>0 futuro).
    Si falta una hora (hueco en la data o borde del periodo), usa la más cercana a t que exista."""
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(offsets)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, o in enumerate(offsets):
            cand = range(o, 0, -1) if o > 0 else range(o, 0)      # de t+o hacia t
            idx = i
            for l in cand:
                q = pos.get(k + pd.Timedelta(hours=int(l)))
                if q is not None:
                    idx = q
                    break
            out[i, j] = X[idx]
    return out


def recency_weights(t, tau_days=None):
    """Peso de cada hora del train: exp(-(días hasta el final)/tau). None = todas iguales."""
    if not tau_days:
        return None
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    d = (ts.max() - ts).total_seconds().values / 86400
    return np.exp(-d / tau_days).astype(np.float64)


SMOOTH_PRESETS = {                       # pesos para las horas t-2, t-1, t, t+1, t+2
    'no':  (0, 0, 1, 0, 0),
    's1w': (0, .15, .7, .15, 0),
    's1':  (0, .25, .5, .25, 0),
    's2w': (.05, .2, .5, .2, .05),
    's2':  (.1, .2, .4, .2, .1),
    's3':  (.2, .2, .2, .2, .2),
}


def smooth_time(P, t, kernels):
    """Suavizado temporal de las predicciones. kernels: 4 tuplas de 5 pesos (una por variable).
    Si falta una hora vecina (hueco o borde), usa la de t."""
    if kernels is None:
        return P
    ts = pd.to_datetime(np.asarray(t).astype(str), format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    idx = np.array([[pos.get(k + pd.Timedelta(hours=o), i) for o in (-2, -1, 0, 1, 2)] for i, k in enumerate(ts)])
    K = np.asarray(kernels, np.float64); K = K / K.sum(1, keepdims=True)      # (4, 5)
    out = np.zeros(P.shape, np.float64)
    for j in range(5):
        out += P[idx[:, j]] * K[:, j]
    return out.astype(np.float32)


def interp_weights(st):
    """Índices/pesos bilineales de la grilla WRF (fila 0 = sur) dentro de la GFS (fila 0 = norte)."""
    glat, glon = st['gfs_lats'], st['gfs_lons']
    fi = (st['wrf_lats'] - glat[0]) / (glat[1] - glat[0])     # índice fraccional en filas GFS
    fj = (st['wrf_lons'] - glon[0]) / (glon[1] - glon[0])
    i0 = np.clip(np.floor(fi).astype(int), 0, len(glat) - 2); di = (fi - i0).astype(np.float32)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(glon) - 2); dj = (fj - j0).astype(np.float32)
    return i0, di, j0, dj


def interp(X, w, chunk=256):
    """X (..., 17, 13, C) -> (..., 70, 35, C) bilineal. Procesa por partes para no usar mucha memoria."""
    i0, di, j0, dj = w
    if X.ndim > 3 and len(X) > chunk:
        out = np.empty(X.shape[:-3] + (len(i0), len(j0), X.shape[-1]), np.float32)
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = interp(X[s:s + chunk], w, chunk)
        return out
    di = di[:, None, None]; dj = dj[None, :, None]
    R0 = X[..., i0, :, :]; R1 = X[..., i0 + 1, :, :]
    top = R0[..., :, j0, :] * (1 - dj) + R0[..., :, j0 + 1, :] * dj
    bot = R1[..., :, j0, :] * (1 - dj) + R1[..., :, j0 + 1, :] * dj
    return (top * (1 - di) + bot * di).astype(np.float32)


def score(pred, true, t=None):
    """Métrica oficial. Si se da t, solo horas evaluadas (00,03,...,21 UTC)."""
    if t is not None:
        m = scored(t); pred, true = pred[m], true[m]
    rmse = np.sqrt(((pred.astype(np.float64) - true) ** 2).mean(axis=(0, 1, 2)))
    return float(1 - (rmse / DEN).mean()), dict(zip(VARS, (1 - rmse / DEN).round(4)))
