"""
Modelo final de Deep Thinkers para el producto: el MISMO de la submission final de Kaggle (v19, 0.51832 en el
leaderboard público): train/submission_notebook.ipynb + hora00_notebook.ipynb + recencia_v19.ipynb.

    mezcla = 0.6 · A'  +  0.4 · B'
    A' = proceso gaussiano local CON RECENCIA (τ = 60 días) y ruido ×0.5, solo   (data/train.npz; sin pesos)
         (las 6 U-Net de Jean Piero, models/unet_*.pt, ya no entran: en la mezcla con B restaban; USAR_UNETS_A)
    B' = B + 0.5 · (P1 − P0), con P1 − P0 promediado en 2 juegos de semillas (0 y +1000)
         B  = ensamble de 28 U-Net residuales, v12 (Jean Luka)          pesos: models/ensemble.pt
         P0 = 10 U-Net de B sin recencia, P1 = las mismas con recencia   pesos: models/recencia_unet_{sin,tau45}{,_s1000}.pt
    00 UTC: final = 0.9 · ridge por píxel (0.8 en RH) + 0.1 · mezcla     (se ajusta con data/train.npz, segundos)

Recencia: el WRF de jul–ago se parece más a las últimas semanas del train. En el GP, el ruido de cada hora del train
se multiplica por exp(edad / 60 días); en las U-Net P1, cada hora se muestrea con peso exp(−edad / 45 días).

El código de A es el del notebook, reorganizado para predecir cualquier rango de horas del GFS
(no solo las 264 horas del test). El GP es una regresión de kernel en forma cerrada: no tiene pesos
entrenables, se ajusta con data/train.npz. La primera vez se calcula y se guarda en models/gp_cache_tau60_lam05.npz
(unos 10–20 min en una laptop); después cada predicción toma alrededor de un minuto.

Uso:
    from modelo_final import ModeloFinal
    m = ModeloFinal()                       # carga todo desde data/ y models/
    Y = m.predecir(X, times)                # X (N,17,13,4) GFS, times 'YYYYMMDDHH' UTC → Y (N,70,35,4), fila 0 = sur
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import cho_factor, cho_solve

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
sys.path.insert(0, str(APP))

PESO_A = 0.6                                    # público: 50/50 → 0.50976 · 60/40 → 0.50996 · 70/30 → 0.50937
TAU_GP = 60.                                    # días; recencia del GP (público 0.51208 → 0.51498)
MEDIAS_UNET = 0.5                               # B' = B + 0.5·(P1 − P0)  (τ60: 0.51498 → 0.51622)
TAU_UNET = 45                                   # días, recencia de P1     (v17, sin U-Net en A: 0.51666)
USAR_UNETS_A = False                            # v17: A = solo GP (con las 6 U-Net de JP: v16)
LAM_GP = 0.5                                    # v19: ruido (lam) de las recetas del GP × 0.5   (0.51666 → 0.51832)
SEMILLAS_UNET = (0, 1000)                       # v19: delta P1 − P0 promediado en 2 juegos de semillas
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])


def _log(msg):
    print(f'[modelo] {msg}', flush=True)


# =============================================================================
# Parte A · proceso gaussiano local + 6 U-Net (código de Jean Piero)
# =============================================================================
LAGS = {'L5': (-2, -1, 0, 1, 2), 'L8': (-9, -6, -3, -1, 0, 1, 3, 6)}
PESO_ACUM = .5
BETA = 1.

b0 = dict(rad=.35, fl=.002, a=2., s=.4, g=1., lw=1., lam=1e-3, vw=(1, 1, 1, 1))
uv = dict(b0, lag='L5', g=.7, lam=6e-3, vw=(1, 1, 3, 3))
RECETA1 = [dict(b0, lag='L8', lagw=(.5, .7, 1, 1, 1.5, 1, 1, .7)), dict(b0, lag='L5', vw=(1, 2, 1, 1)), uv, uv]
RECETA2 = [
 dict(lam=6e-3, lag='L8', lt=10.6003, rad=.2956, fl=.0026, a=4.1565, s=.2526, g=.4424, lw=3.2561, vw=(.6399, .8400, .7391, .5331)),
 dict(lam=1e-3, lag='L5', lt=2.9669, rad=.2731, fl=.0006, a=1.6575, s=.2748, g=.7032, lw=2.0045, vw=(.1243, 2.6982, 4.4601, .4233)),
 dict(lam=3e-3, lag='L5', lt=.7892, rad=.3828, fl=.0030, a=1.4814, s=.2527, g=.3385, lw=1.5755, vw=(.1119, 3.2591, 35.2904, 1.5962)),
 dict(lam=3e-3, lag='L5', lt=.6891, rad=.3526, fl=.0011, a=1., s=.2884, g=.3443, lw=1.4818, vw=(.0672, 2.7104, 11.799, 2.7950))]
RECETA3 = [
 dict(lam=1.2e-2, lag='L8', lt=3.8927, rad=.3265, fl=.0013, a=6.4103, s=.2526, g=.2850, lw=2.4061, vw=(1.0571, .2043, 1.0137, .2602), an=1.4032, dx=.197, dy=-.1519),
 dict(lam=1e-3, lag='L5', lt=4.0145, rad=.2860, fl=.0007, a=1., s=.2503, g=1.2207, lw=2.0712, vw=(.1825, 3.1284, 3.9470, .2632), an=1.1893, dx=.0352, dy=.0586),
 dict(lam=6e-3, lag='L5', lt=3.4424, rad=.4130, fl=.0015, a=2.8518, s=.1888, g=.3182, lw=1.8, vw=(.2751, 5.5428, 37.1972, 1.2279), an=1.0745, dx=.153, dy=-.0432),
 dict(lam=3e-3, lag='L5', lt=1., rad=.3457, fl=.0007, a=.9178, s=.2679, g=.2655, lw=1.3379, vw=(.0813, 2.7104, 11.799, 3.2643), an=1.0447, dx=0., dy=.0383)]
RECETAS = (RECETA1, RECETA2, RECETA3)
RECETAS_FINAL = tuple([dict(r, lam=r['lam'] * LAM_GP) for r in R] for R in RECETAS)   # v19

PESO_GP = {            #  RH      T       U       V      (pesos del GP frente a sus U-Net, por grupo de hora UTC)
    (0,):           [0.8023, 1.0000, 0.7446, 0.7900],
    (3, 6, 9, 12):  [0.9286, 0.8181, 0.7124, 0.7523],
    (15, 18, 21):   [0.8734, 0.9296, 0.8908, 0.7616],
}
T5, T7 = (-2, -1, 0, 1, 2), (-6, -3, -1, 0, 1, 3, 6)
UNETS = {   # nombre: (L, ancho, film, drop, lags)
    'unet_5h':      (5, 32, True, .1, T5),
    'unet_7h':      (7, 32, True, .2, T7),
    'unet_ancha':   (3, 48, True, .2, (-2, -1, 0)),
    'unet_mixup':   (3, 32, True, .1, (-2, -1, 0)),
    'unet_metrica': (3, 32, False, .1, (-2, -1, 0)),
    'unet_huber':   (3, 32, False, .1, (-2, -1, 0)),
}


def _grupo_hora(h):
    """Horas evaluadas: 00 / 03–12 / 15–21 UTC. Las demás horas usan el grupo de la hora evaluada más cercana."""
    s = int(round(h / 3) * 3) % 24
    for g in PESO_GP:
        if s in g:
            return g


class ParteA:
    def __init__(self, train, static, cache=RAIZ / 'models' / 'gp_cache_tau60_lam05.npz', dev='cpu', models=RAIZ / 'models'):
        self.Xtr, self.Ytr = train['X'], train['Y']
        self.ttr = np.asarray(train['times']).astype(str)
        dias = (pd.to_datetime(self.ttr, format='%Y%m%d%H') - pd.Timestamp('2024-01-01')).total_seconds().values / 86400
        self.recencia = np.exp(-(dias.max() - dias) / TAU_GP)           # 1 en la última hora del train
        self.st, self.dev, self.cache_path, self.models = static, dev, Path(cache), Path(models)
        self.N = len(self.ttr)
        self.Y = self.Ytr.reshape(self.N, 2450, 4)
        self.glat, self.glon = np.asarray(static['gfs_lats']), np.asarray(static['gfs_lons'])
        self.wlat, self.wlon = np.asarray(static['wrf_lats']), np.asarray(static['wrf_lons'])
        self.cache = None

    # ---- índices sobre [train | consulta], como en el notebook ----
    def _preparar(self, Xq, tq):
        self.M = len(tq)
        self.XA = np.concatenate([self.Xtr, Xq]).astype(np.float32)
        self.tall = np.concatenate([self.ttr, np.asarray(tq).astype(str)])
        ts = pd.to_datetime(self.tall, format='%Y%m%d%H')
        self.horas = np.array([int(k[-2:]) for k in self.tall])
        self.t_h = ((ts - ts[0]).total_seconds().values / 3600).astype(int)
        self.FASE = (self.horas * 2 * math.pi / 24).astype(np.float32)
        DIA = np.array([k[:8] for k in self.tall]); self.ACUM = np.empty_like(self.XA)
        for a, b in ((0, self.N), (self.N, self.N + self.M)):      # media del GFS desde las 00 UTC, sin mezclar train y consulta
            for d in np.unique(DIA[a:b]):
                ix = a + np.where(DIA[a:b] == d)[0]
                self.ACUM[ix] = np.cumsum(self.XA[ix], 0) / np.arange(1, len(ix) + 1)[:, None, None, None]

    def indices_lag(self, lags, mismo_dia=False):
        N, M, horas, t_h = self.N, self.M, self.horas, self.t_h
        out = np.zeros((N + M, len(lags)), int)
        for a, b in ((0, N), (N, N + M)):
            th = t_h[a:b]; ini = th - horas[a:b]
            for j, l in enumerate(lags):
                q = th + l
                if mismo_dia: q = np.clip(q, ini, ini + 23)
                p = np.searchsorted(th, q).clip(1, len(th) - 1)
                out[a:b, j] = np.where(np.abs(th[p-1] - q) <= np.abs(th[p] - q), p - 1, p) + a
        return out

    def climatologia(self, idx):
        return np.stack([self.Y[idx[self.horas[idx] == k]].mean(0) for k in range(24)])

    # ---- proceso gaussiano ----
    def k_hora(self, i, j, s):
        return np.exp((np.cos(self.FASE[i][:, None] - self.FASE[j][None]) - 1) / s ** 2)

    @staticmethod
    def bloques(nf=14, nc=5):
        r, c = np.arange(70) * nf // 70, np.arange(35) * nc // 35; b = (r[:, None] * nc + c[None]).ravel()
        return [np.where(b == k)[0] for k in range(nf * nc)]

    def peso_gfs(self, la, lo, p):
        ry, rx = p['rad'] * p.get('an', 1.), p['rad'] / p.get('an', 1.)
        w = np.exp(-((self.glat[:, None] - la - p.get('dy', 0.)) ** 2 / (2 * ry ** 2)
                     + (self.glon[None] - lo - p.get('dx', 0.)) ** 2 / (2 * rx ** 2))) + p['fl']
        return (w / w.mean()).astype(np.float32)

    def ventana(self, trn, p):
        lg = LAGS[p['lag']]
        Z = np.concatenate([self.XA[self.indices_lag(lg, mismo_dia=True)].astype(np.float32), self.ACUM[:, None]], 1)
        m, s = Z[trn].mean(0), Z[trn].std(0) + 1e-3; Z -= m; Z /= s
        Z[:, -1:] *= np.sqrt(PESO_ACUM)
        lt = list(p.get('lagw') or [p.get('lt', 1.) if l == 0 else 1. for l in lg])
        lt = np.array(lt + [np.mean(lt) * PESO_ACUM], np.float32)
        Z *= np.sqrt(lt / lt.mean())[None, :, None, None, None]
        vw = np.array(p['vw'], np.float32); Z *= np.sqrt(vw / vw.mean())
        return Z

    def peso_hora(self, trn, k, c):
        h = self.horas
        a = np.stack([((self.Y[trn[h[trn] == hh]][..., k] - c[hh][None, :, k]) ** 2).mean() for hh in range(24)])
        w = (a / a.mean())[h[trn]] ** (-BETA); w = w / w.mean()
        r = self.recencia[trn]; return w * r / r.mean()            # recencia: más ruido a las horas viejas (v16+)

    def gp_variable(self, trn, qa, p, k, c, clave, nuevo):
        """Como en el notebook, pero K⁻¹·y (lo único caro) se guarda en caché: solo depende del train."""
        n = len(trn); Z = self.ventana(trn, p)
        pt, pq = p['a'] + self.k_hora(trn, trn, p['s']), p['a'] + self.k_hora(qa, trn, p['s'])
        out = np.empty((len(qa), 2450), np.float32)
        for ib, b in enumerate(self.bloques()):
            w = np.sqrt(self.peso_gfs(self.wlat[b // 35].mean(), self.wlon[b % 35].mean(), p))[None, None, :, :, None]
            A, B = (Z[trn] * w).reshape(n, -1), (Z[qa] * w).reshape(len(qa), -1)
            Gq = B @ A.T / A.shape[1]; dq = (B ** 2).sum(1) / B.shape[1]
            if clave in nuevo:                                     # primera vez: Cholesky con el train
                G = A @ A.T / A.shape[1]; da = np.diag(G).copy()
                K = p['lw'] * G + np.exp(-np.maximum(da[:, None] + da[None] - 2 * G, 0) / (2 * p['g'])); K *= pt; K += .1 * (pt - p['a']); del G
                K.flat[::n + 1] += p['lam'] * n / self.peso_hora(trn, k, c)
                obj = self.Y[np.ix_(trn, b, [k])][..., 0] - c[self.horas[trn]][:, b, k]
                alpha = cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), obj, check_finite=False); del K
                nuevo[clave]['alpha'][:, b] = alpha; nuevo[clave]['da'][ib] = da
            else:
                alpha, da = self.cache[f'{clave}_alpha'][:, b], self.cache[f'{clave}_da'][ib]
            del A, B
            Kq = p['lw'] * Gq + np.exp(-np.maximum(dq[:, None] + da[None] - 2 * Gq, 0) / (2 * p['g'])); Kq *= pq; Kq += .1 * (pq - p['a'])
            out[:, b] = Kq @ alpha
        return out + c[self.horas[qa]][..., k]

    def gp(self, qa):
        trn = np.arange(self.N); c = self.climatologia(trn)
        if self.cache is None and self.cache_path.exists():
            with np.load(self.cache_path, allow_pickle=False) as archive:
                self.cache = dict(archive)
        if getattr(self, 'require_prepared_cache', False):
            expected = {f'r{r}v{v}_{suffix}': shape for r in range(1, 4) for v in range(4)
                        for suffix, shape in (('alpha', (self.N, 2450)), ('da', (70, self.N)))}
            if self.cache is None or any(key not in self.cache or self.cache[key].shape != dims for key, dims in expected.items()):
                raise RuntimeError('Caché GP v19 ausente o incompleta; inferencia rechazada sin reajuste.')
        P = 0; nuevo = {}
        for i, receta in enumerate(RECETAS_FINAL, 1):
            t0 = time.time(); Pk = []
            for k in range(4):
                clave = f'r{i}v{k}'
                if self.cache is None or f'{clave}_alpha' not in self.cache:
                    nuevo[clave] = dict(alpha=np.empty((self.N, 2450), np.float32), da=np.empty((70, self.N), np.float32))
                Pk.append(self.gp_variable(trn, qa, receta[k], k, c, clave, nuevo))
            Pr = np.stack(Pk, -1); Pr[..., 0] = Pr[..., 0].clip(0, 100); P = P + Pr / 3
            _log(f'GP receta {i}/3 lista ({time.time() - t0:.0f} s{", primera vez: se guarda en caché" if nuevo else ""})')
            if nuevo:                                  # se guarda tras cada receta: si se corta, no se pierde lo hecho
                d = dict(self.cache or {})
                for clave, v in nuevo.items():
                    d[f'{clave}_alpha'], d[f'{clave}_da'] = v['alpha'], v['da']
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_path.with_suffix('.tmp.npz'); np.savez(tmp, **d); os.replace(tmp, self.cache_path)
                self.cache = d; nuevo = {}
                _log(f'caché del GP guardada en {self.cache_path}')
        return P

    # ---- 6 U-Net ----
    def unets(self, qa):
        from modelo.unet import UNet
        st, dev = self.st, self.dev
        trn = np.arange(self.N)
        mu, sd = self.XA[trn].mean((0, 1, 2)), self.XA[trn].std((0, 1, 2))
        Xn = torch.from_numpy(((self.XA - mu) / sd).astype(np.float32)).permute(0, 3, 1, 2).to(dev)
        clim = self.climatologia(trn); sse = np.zeros(4)
        for c in np.array_split(trn, 8): sse += ((self.Y[c] - clim[self.horas[c]]).astype(np.float64) ** 2).sum((0, 1))
        asd = np.sqrt(sse / (len(trn) * 2450)).astype(np.float32)
        HT = torch.tensor(self.horas, device=dev)
        P = 0
        for nombre, (L, w, film, drop, lags) in UNETS.items():
            red = UNet(st, L, w=w, film=film, drop=drop, dev=dev).to(dev)
            sdict = torch.load(self.models / f'{nombre}.pt', map_location=dev, weights_only=True)
            red.load_state_dict({k: v.float() for k, v in sdict.items()}); red.eval()
            Lt = torch.from_numpy(self.indices_lag(list(lags))).to(dev)
            out = np.empty((len(qa), 70, 35, 4), np.float32)
            with torch.no_grad():
                for a in range(0, len(qa), 64):
                    i = torch.from_numpy(qa[a:a+64]).to(dev)
                    out[a:a+64] = red(Xn[Lt[i]], HT[i]).permute(0, 2, 3, 1).float().cpu().numpy()
            P = P + (out * asd + clim[self.horas[qa]].reshape(len(qa), 70, 35, 4)).reshape(-1, 2450, 4) / len(UNETS)
        return P

    def predecir(self, Xq, tq):
        self._preparar(Xq, tq); qa = self.N + np.arange(self.M)
        P_gp = self.gp(qa)
        if not USAR_UNETS_A:                                   # v17: A = solo GP
            P = P_gp.copy(); P[..., 0] = P[..., 0].clip(0, 100)
            return P.reshape(-1, 70, 35, 4)
        P_un = self.unets(qa)
        hq = self.horas[qa]; P = np.empty_like(P_gp)
        for i, h in enumerate(hq):
            w = np.array(PESO_GP[_grupo_hora(h)], np.float32)
            P[i] = P_gp[i] * w + P_un[i] * (1 - w)
        P[..., 0] = P[..., 0].clip(0, 100)
        return P.reshape(-1, 70, 35, 4)


# =============================================================================
# Corrección 00 UTC (hora00_notebook.ipynb): el WRF se reinicia cada día a las 00 UTC y a esa hora es casi una
# interpolación del GFS. Ridge por píxel sobre la vecindad GFS 4×4, ajustado con las 00 UTC del train.
# =============================================================================
CFG00 = {0: ((0, 1), 3.), 1: ((1,), .3), 2: ((2,), .3), 3: ((2, 3), 1.)}   # variable → (entradas GFS, λ)
PESO_RIDGE = np.array([.8, .9, .9, .9])


class Hora00:
    def __init__(self, train, static):
        gl, go, wl, wo = (np.asarray(static[k]) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons'))
        fi, fj = (wl - gl[0]) / (gl[1] - gl[0]), (wo - go[0]) / (go[1] - go[0])
        self.VEC = [(min(max(int(np.floor(fi[i])) - 1, 0), 17 - 4), min(max(int(np.floor(fj[j])) - 1, 0), 13 - 4))
                    for i in range(70) for j in range(35)]
        h0 = np.where([k.endswith('00') for k in np.asarray(train['times']).astype(str)])[0]
        self.Xtr = train['X'][h0].astype(np.float64); self.Y0 = train['Y'][h0].reshape(len(h0), 2450, 4).astype(np.float64)

    def entradas(self, X, vs):
        F = np.empty((len(X), 2450, 16 * len(vs)))
        for p, (i0, j0) in enumerate(self.VEC):
            F[:, p] = X[:, i0:i0 + 4, j0:j0 + 4][..., list(vs)].reshape(len(X), -1)
        return F

    @staticmethod
    def ridge(Ftr, ytr, Fq, lam):
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; A, B = (Ftr - mu) / sd, (Fq - mu) / sd; ym = ytr.mean(0)
        G = np.einsum('npi,npj->pij', A, A) + lam * np.eye(A.shape[2])[None]
        W = np.linalg.solve(G, np.einsum('npi,np->pi', A, ytr - ym)[..., None])[..., 0]
        return np.einsum('npi,pi->np', B, W) + ym

    def corregir(self, P, X, times):
        """P (N,70,35,4): en las horas 00 UTC, PESO_RIDGE · ridge + (1 − PESO_RIDGE) · P."""
        m = np.array([k.endswith('00') for k in times])
        if not m.any():
            return P
        Xq = np.asarray(X, np.float64)[m]
        R = np.stack([self.ridge(self.entradas(self.Xtr, vs), self.Y0[:, :, v], self.entradas(Xq, vs), lam)
                      for v, (vs, lam) in CFG00.items()], -1)
        R[..., 0] = R[..., 0].clip(0, 100)
        P = P.copy(); P[m] = PESO_RIDGE * R.reshape(-1, 70, 35, 4) + (1 - PESO_RIDGE) * P[m]
        return P


# =============================================================================
# Modelo final = 0.6 · A' + 0.4 · B'  (+ corrección 00 UTC)
# =============================================================================
class ModeloFinal:
    def __init__(self, data=RAIZ / 'data', models=RAIZ / 'models', dev=None, gp_cache=None):
        # Producto: CPU por defecto; cualquier uso de GPU requiere autorización explícita.
        dev = dev or 'cpu'
        data, models = Path(data), Path(models)
        sufijos = [f'_s{s}' if s else '' for s in SEMILLAS_UNET]
        pesos_P = [(models / f'recencia_unet_sin{x}.pt', models / f'recencia_unet_tau{TAU_UNET}{x}.pt') for x in sufijos]
        for f in (data / 'train.npz', data / 'static.npz', models / 'ensemble.pt', *sum(pesos_P, ())):
            if not f.exists():
                raise FileNotFoundError(f'Falta {f}. Ver README: data/ se baja de Kaggle y los pesos .pt grandes de Drive.')
        self.static = dict(np.load(data / 'static.npz')); train = dict(np.load(data / 'train.npz'))
        self.A = ParteA(train, self.static, cache=Path(gp_cache) if gp_cache is not None else models / 'gp_cache_tau60_lam05.npz', dev=dev, models=models)
        self.A.require_prepared_cache = gp_cache is not None  # product never fits on request
        self.h00 = Hora00(train, self.static)
        from modelo.ensamble import load_ensemble
        self.B = load_ensemble(str(models / 'ensemble.pt'), self.static)
        self.P = [(load_ensemble(str(a), self.static), load_ensemble(str(b), self.static)) for a, b in pesos_P]   # (P0, P1) por semilla
        self.dev = dev

    def gp_listo(self):
        return self.A.cache_path.exists()

    def predecir(self, X, times, partes=False):
        """X (N,17,13,4) GFS horario (RH %, T K, U, V m/s; fila 0 = norte), times 'YYYYMMDDHH' UTC.
        Devuelve (N,70,35,4) a 3 km, fila 0 = sur. partes=True devuelve también A' y B' por separado."""
        from modelo.ensamble import predict_hours
        X = np.asarray(X, np.float32); times = np.asarray(times).astype(str)
        t0 = time.time(); PA = self.A.predecir(X, times); _log(f'parte A lista ({time.time() - t0:.0f} s)')
        t0 = time.time(); PB = predict_hours(self.B, X, times, self.static, self.dev).astype(np.float64)
        for P0, P1 in self.P:                                 # B' = B + 0.5 · media por semilla de (P1 − P0)
            PB += MEDIAS_UNET / len(self.P) * (predict_hours(P1, X, times, self.static, self.dev).astype(np.float64)
                                               - predict_hours(P0, X, times, self.static, self.dev))
        _log(f'parte B lista ({time.time() - t0:.0f} s)')
        P = PESO_A * PA + (1 - PESO_A) * PB
        P = self.h00.corregir(P, X, times)
        P[..., 0] = P[..., 0].clip(0, 100)
        P = P.astype(np.float32)
        return (P, PA, PB.astype(np.float32)) if partes else P
