"""
Caso real: qué habría pasado en febrero–junio de 2024 si un agricultor hubiera usado el GFS de 27 km
en vez del clima a 3 km. Usa solo la data oficial (data/train.npz): el WRF a 3 km es la referencia física
que el modelo de Chakra 3K aprendió a reproducir.
"""
import numpy as np
import pandas as pd

from common import interp, interp_weights

ZONA_AGRICOLA = (2500, 4000)     # m: donde se siembra papa, maíz, quinua y haba en el Callejón


def calcular(data_dir, static):
    tr = np.load(f'{data_dir}/train.npz')
    X, Y, t = tr['X'], tr['Y'], tr['times'].astype(str)
    I = interp(X.astype(np.float32), interp_weights(static))
    h = pd.to_datetime(t, format='%Y%m%d%H') - pd.Timedelta(hours=5)
    noche = np.asarray((h - pd.Timedelta(hours=8)).normalize())
    m = np.asarray((h.hour >= 18) | (h.hour <= 8))
    W, G, N = [], [], []
    for d in np.unique(noche[m]):
        k = m & (noche == d)
        if k.sum() < 10:
            continue
        W.append(Y[k, ..., 1].min(0) - 273.15); G.append(I[k, ..., 1].min(0) - 273.15); N.append(pd.Timestamp(d))
    W, G = np.array(W), np.array(G)
    agro = (static['dem'] >= ZONA_AGRICOLA[0]) & (static['dem'] <= ZONA_AGRICOLA[1])
    w, g = W[:, agro], G[:, agro]
    hel = w <= 0
    stats = dict(noches=len(N), pixeles=int(agro.sum()), heladas=int(hel.sum()),
                 avisos_gfs=int((g <= 0).sum()), falsas=int(((g <= 0) & (w > 2)).sum()),
                 no_vistas=int((hel & (g > 2)).sum()), error_gfs=float(np.abs(w - g).mean()))
    malas = ((g <= 0) & (w > 2)).sum(1) + (hel & (g > 2)).sum(1)
    k = int(np.argmax(malas))
    return stats, N[k], W[k], G[k], agro


def categorias(w, g, agro):
    """0 fuera de la zona agrícola · 1 sin helada (bien) · 2 helada avisada · 3 falsa alarma · 4 helada no vista."""
    c = np.ones_like(w, dtype=int)
    c[(w <= 0) & (g <= 2)] = 2
    c[(g <= 0) & (w > 2)] = 3
    c[(w <= 0) & (g > 2)] = 4
    c[~agro] = 0
    return c
