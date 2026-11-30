"""R32 continuation: fixed E0/E1 screens with spatial and temporal controls."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .terrain import local_fit


def anomaly(x, hours, n):
    clock = hours % 24
    climatology = np.stack([x[:n][clock[:n] == j].mean(0) for j in range(24)])
    return x - climatology[clock], climatology[clock]


def seasonal_local(x, y, dates, relief, n):
    center = np.mean(dates[:n])
    s = ((dates-center) / max(np.ptp(dates[:n])/2, 1)).clip(-1, 1)
    x = x / x[:n].std(0).clip(.02)
    z = np.concatenate((x, .3 * x * (s[:, None] * relief[None, :])[..., None]), axis=2)
    return pixel_ridge(z,y,n)


def pixel_ridge(z, y, n):
    # Unlike local_fit, do not rescale the interaction independently per pixel:
    # this preserves the intended spatial change in the prior on slope drift.
    mu, ym = z[:n].mean(0), y.mean(0)
    a = z[:n] - mu
    gram = np.einsum('tpi,tpj->pij', a, a, optimize=True) + .2*n*np.eye(a.shape[-1])
    coef = np.linalg.solve(gram, np.einsum('tpi,tpv->piv', a, y-ym, optimize=True))
    return np.einsum('tpi,piv->tpv', z[n:]-mu, coef) + ym


def pooled(x, y, q, groups):
    mu, ym = x.mean(0), y.mean(0)
    x, y, q = x-mu, y-ym, q-mu
    sign = np.where(groups, 1., -1.)[:, None]
    a = np.c_[x, .35 * sign * x]
    # b_global ± a contracted deviation; no age change to the intercept.
    coef = cho_solve(cho_factor(a.T@a + .05 * len(a) * np.eye(a.shape[1])), a.T@y)
    return np.c_[q, .35 * q] @ coef + ym


def derivatives(field, spacing):
    """Divergence and vertical curl in physical wind units on the coarse grid."""
    dy, dx = np.gradient(field, *spacing, axis=(1, 2))
    return np.stack((dx[..., 0]+dy[..., 1], dx[..., 1]-dy[..., 0]), axis=-1)


def derivative_fit(x, y, q, grid, qy, qx, weight):
    if not weight:
        return ridge(x, y, q)
    a, b = qy.T@grid.py, qx.T@grid.px
    units = S[2:] / np.sqrt(np.prod(S[2:]))
    modes = np.eye(y.shape[1]).reshape(y.shape[1], *grid.shape, 2)
    coarse = Grid.apply(np.linalg.inv(a), np.linalg.inv(b), modes) * units
    # Normalize the derivative penalty to match the raw coefficient metric on average.
    op = derivatives(coarse, grid.spacing).reshape(y.shape[1], -1)
    return output_metric_ridge(x,y,q,op,weight)


def output_metric_ridge(x,y,q,op,weight):
    gram = op @ op.T
    e, v = eigh(gram)
    mass = 1 + weight*np.maximum(e, 0)/max(e.mean(),1e-20)
    xc, yc = x-x.mean(0), y-y.mean(0)
    eig, u = eigh(xc.T@xc)
    rhs = u.T@xc.T@yc@v
    return (q-x.mean(0))@u@(rhs/(np.maximum(eig,0)[:,None]+.05*len(x)/mass))@v.T + y.mean(0)


def corridor(dem):
    """Discrete descent catchments; lowest boundary saddle ranks adjacent basins."""
    ids = np.arange(dem.size).reshape(dem.shape)
    pairs = np.concatenate([np.c_[a.ravel(), b.ravel()] for a,b in
                            [(ids[:,:-1],ids[:,1:]), (ids[:-1],ids[1:])]])
    z = dem.ravel()
    parent = np.arange(len(z))
    for a, b in pairs:
        if z[b] < z[parent[a]]:
            parent[a] = b
        if z[a] < z[parent[b]]:
            parent[b] = a
    while np.any(parent[parent] != parent):
        parent = parent[parent]
    roots, label = np.unique(parent, return_inverse=True)
    membership = (label[None, :] == np.arange(len(roots))[:, None]).astype(float)
    average = membership / membership.sum(1, keepdims=True)
    xy = np.column_stack(np.unravel_index(np.arange(len(z)), dem.shape))
    distance = cdist(average@xy, average@xy)
    saddle = np.full(distance.shape, np.inf)
    for a, b in pairs:
        i, j = label[a], label[b]
        if i != j:
            barrier = max(z[a], z[b]) - .5*(z[roots[i]]+z[roots[j]])
            saddle[i,j] = saddle[j,i] = min(saddle[i,j], barrier)
    valid = np.isfinite(saddle).any(1)
    indices = np.arange(len(roots))
    topo = np.where(valid, saddle.argmin(1), indices)
    flat = np.where(valid, np.where(np.isfinite(saddle), distance, np.inf).argmin(1), indices)
    return (average[topo]-average)[label], (average[flat]-average)[label], len(roots)


def coupled(x, y, q, coreg):
    """Solve K_linear ⊗ I + K_RBF ⊗ coreg in the 2-channel eigenbasis."""
    k = x@x.T / x.shape[1]
    kq = q@x.T / x.shape[1]
    r = np.exp(-.5*cdist(x,x,'sqeuclidean')/x.shape[1])
    rq = np.exp(-.5*cdist(q,x,'sqeuclidean')/x.shape[1])
    e,v = eigh(coreg)
    ym = y.mean(0)
    yc = (y-ym) @ v
    out = []
    for i,s in enumerate(e):
        gram = .5*(k + s*r) + np.eye(len(x))
        out.append(.5*(kq+s*rq) @ cho_solve(cho_factor(gram), yc[..., i]))
    return np.stack(out, axis=-1) @ v.T + ym


def coregional(y):
    yy = (y-y.mean(0)).reshape(-1, 2)
    cov = yy.T@yy
    return .5*np.eye(2) + cov/max(np.trace(cov), 1e-20)


def smoke():
    rng = np.random.default_rng(32)
    x, y, q = rng.normal(size=(24,4)), rng.normal(size=(24,3,2)), rng.normal(size=(7,4))
    identity = np.eye(2)
    a = coupled(x,y,q,identity)
    np.testing.assert_allclose(a[:1], coupled(x,y,q[:1],identity), atol=1e-12)
    np.testing.assert_allclose(a[...,0], coupled(x,y*np.array([1,0]),q,identity)[...,0], atol=1e-12)
    b = y.copy(); b[...,1] = 3*b[...,0]
    assert not np.allclose(coupled(x,b,q,coregional(b)), coupled(x,b,q,identity))
    dem = np.array([[0.,1.,5.,1.,0.], [.5,2.,6.,2.,.5]])
    t,f,n = corridor(dem)
    assert n == 2
    np.testing.assert_allclose(t.sum(1), 0, atol=1e-14)
    np.testing.assert_allclose(t,f)
    z = np.zeros((1,3,3,2)); z[...,0] = np.arange(3.)
    v = derivatives(z,(1,1))
    np.testing.assert_allclose(v[...,0],1)
    np.testing.assert_allclose(v[...,1],0)
    x = rng.normal(size=(24,5,2)); y = rng.normal(size=(18,5,2))
    dates = np.arange(24)
    f = seasonal_local(x,y,dates,np.ones(5),18)
    np.testing.assert_allclose(f[:1],seasonal_local(x[:19],y,dates[:19],np.ones(5),18))
    print('smoke: PASS', flush=True)


def main():
    smoke()
    started = datetime.now().astimezone().isoformat(timespec='seconds')
    d,m = inputs()
    grid = Grid(d.static,9)
    dem = d.static['dem']
    coarse_dem = grid.down(dem[None,...,None])[0,...,0]
    relief = (dem-grid.up(coarse_dem[None,...,None])[0,...,0]).ravel()
    relief = (.5+np.abs(relief)/max(np.abs(relief).mean(),1)).clip(.5,3)
    relief /= np.sqrt(np.mean(relief**2))
    topo, flat, basins = corridor(coarse_dem)
    rows, seconds = {}, {}
    for cut in CUTS:
        tr, va, _, h, t0 = setup(d,cut)
        x,y,q,off,qy,qx = design(d,grid,tr,va,h)
        sd = x.std(0).clip(.03); mu = x.mean(0)
        pc = PCA(n_components=32, random_state=32, svd_solver='randomized').fit((x-mu)/sd)
        x,q = [pc.transform((a-mu)/sd)/pc.explained_variance_.clip(.01)**.5 for a in (x,q)]
        ids = np.r_[tr,va]; n = len(tr)
        raw = bilinear(d.x[ids],d.static).astype(float)/S
        xr,_ = anomaly(raw,h[ids],n)
        yr,_ = anomaly(d.y[tr].astype(float)/S,h[tr],n)
        ref,truth = reference(d,cut,m),d.y[va]
        base = evaluate(ref,truth)
        rows[cut] = {'r28': dict(sse=base.tolist())}
        seconds[cut] = {}
        es = np.square((ref.astype(float)-truth)/S)
        height = np.digitize(dem,np.quantile(dem,[1/3,2/3]))
        regions = [height==i for i in range(3)]

        def record(name, candidate, channels, tick, coarse_only=False):
            p = ref.astype(float)
            change = candidate - p[...,channels]
            p[...,channels] += .25*(grid.parts(change)[0] if coarse_only else change)
            p[...,0] = p[...,0].clip(0,100)
            ss = evaluate(p,truth)
            error = (p-truth)/S
            c,f = grid.parts(error)
            rows[cut][name] = dict(sse=ss.tolist(), coarse=float(np.square(c).sum()),
                                    fine=float(np.square(f).sum()),
                                    regional=[np.square(error[:, g]).sum((0,1)).tolist() for g in regions],
                                    regional_r28=[es[:,g].sum((0,1)).tolist() for g in regions],
                                    episodes={w: episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name] = perf_counter() - tick

        rh,uv = slice(0,2),slice(2,4)
        for name,z in [('B03-uniform',np.ones_like(relief)),('B03-relief',relief)]:
            tick = perf_counter()
            fitted = seasonal_local(xr[...,rh].reshape(len(ids),-1,2),yr[...,rh].reshape(n,-1,2),h[ids],z,n)
            # Reindex the prefix climatology explicitly by UTC hour, not by row.
            climate = np.stack([(d.y[tr[h[tr]%24==j],...,rh]/S[:2]).mean(0) for j in range(24)])
            record(name,(fitted.reshape(len(va),*dem.shape,2)+climate[h[va]%24])*S[:2],rh,tick)

        for name, fit in [('ridge',lambda: ridge(x,y,q)),
                          ('B06-pooling',lambda: pooled(x,y,q,h[tr]>=np.median(h[tr]))),
                          ('C04-derivative',lambda: derivative_fit(x,y,q,grid,qy,qx,1)),
                          ('D05-independent',lambda: coupled(x,y.reshape(n,-1,2),q,np.eye(2))),
                          ('D05-coregional',lambda: coupled(x,y.reshape(n,-1,2),q,coregional(y.reshape(n,-1,2))))]:
            tick = perf_counter()
            pred = Grid.apply(qy,qx,fit().reshape(len(va),*grid.shape,2))*S[2:]
            record(name,off[...,uv]+pred,uv,tick,True)

        xc = grid.down(xr).reshape(len(ids),-1,4)
        yc = grid.down(yr).reshape(n,-1,4)[...,uv]
        cy24 = np.stack([(d.y[tr[h[tr]%24==j],...,uv]/S[2:]).mean(0) for j in range(24)])
        for name,w in [('C06-anchor',None),('C06-centroid',flat),('C06-saddle',topo)]:
            tick = perf_counter()
            z = xc if w is None else np.concatenate((xc, w@xc),axis=-1)
            pred = local_fit(z[:n],yc,z[n:],list(range(z.shape[-1]))).reshape(len(va),*grid.shape,2)
            record(name,(cy24[h[va]%24]+grid.up(pred))*S[2:],uv,tick,True)
    panel = {n: summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation.json',dict(rows=rows,panel=panel,seconds=seconds,basins=basins,started=started,
                                        finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in panel.items()},flush=True)


if __name__ == '__main__':
    main()
