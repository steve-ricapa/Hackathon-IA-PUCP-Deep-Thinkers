"""Third continuation block: geometric features, adaptive bases and stability."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation import anomaly, pixel_ridge
from .seasonal import sun
from .terrain import horizons


def varying_gp(x,y,q,a,b,kind):
    def kernel(z,t):
        linear = z@x.T/x.shape[1]
        state = np.exp(-.5*(t[:,None]-a[None,:])**2)
        if kind == 'linear': return linear
        return linear + .5*(linear*state if kind == 'varying' else state)
    ym = y.mean(0)
    return kernel(q,b)@cho_solve(cho_factor(kernel(x,a)+np.eye(len(x))),y-ym)+ym


def hats(weights, count):
    axis = np.arange(len(weights))
    cdf = np.cumsum((weights[:-1]+weights[1:])/2)
    nodes = np.interp(np.linspace(0,1,count), np.r_[0,cdf/cdf[-1]], axis)
    return np.column_stack([np.interp(axis,nodes,col) for col in np.eye(count)])


def stable_axes(x,y,stable):
    def moment(a,b):
        c = (a-a.mean(0)).T@(b-b.mean(0))/len(a)
        return c@c.T
    if stable:
        m = len(x)//2
        a,b = moment(x[:m],y[:m]),moment(x[m:],y[m:])
        floor = .1 * (np.trace(a)+np.trace(b))/(2*len(a))
        mat = np.linalg.inv(a+floor*np.eye(len(a)))+np.linalg.inv(b+floor*np.eye(len(b)))
        return eigh(mat,subset_by_index=(0,7))[1]
    return eigh(moment(x,y),subset_by_index=(x.shape[1]-8,x.shape[1]-1))[1]


def hinges(x,y,q,adaptive):
    knots = np.quantile(x[:,:12],[.25,.5,.75],axis=0).T
    def features(a):
        a = np.clip(a[:,:12], x[:,:12].min(0), x[:,:12].max(0))
        return np.maximum(a[...,None]-knots,0).reshape(len(a),-1)
    a,b = features(x),features(q)
    mu, sd = a.mean(0), a.std(0).clip(.02)
    a,b = (a-mu)/sd,(b-mu)/sd
    if adaptive:
        chosen = []
        for _ in range(12):
            z = np.c_[x,.5*a[:,chosen]]
            residual = y-ridge(z,y,z)
            value = np.linalg.norm(a.T@residual,axis=1)
            value[chosen] = -np.inf
            chosen.append(int(value.argmax()))
    else:
        chosen = np.arange(1,36,3)
    return ridge(np.c_[x,.5*a[:,chosen]],y,np.c_[q,.5*b[:,chosen]])


def smoke():
    a = hats(np.arange(1.,12.),5)
    np.testing.assert_allclose(a.sum(1),1)
    assert np.linalg.matrix_rank(a) == 5
    rng = np.random.default_rng(32)
    x,y,q = rng.normal(size=(40,12)),rng.normal(size=(40,3)),rng.normal(size=(4,12))
    a,b = rng.normal(size=40),rng.normal(size=4)
    p = varying_gp(x,y,q,a,b,'varying')
    np.testing.assert_allclose(p[:1],varying_gp(x,y,q[:1],a,b[:1],'varying'),atol=1e-12)
    v = stable_axes(x,y,True)
    np.testing.assert_allclose(v.T@v,np.eye(8),atol=1e-12)
    np.testing.assert_allclose(hinges(x,y,q,True)[:1],hinges(x,y,q[:1],True),atol=1e-12)
    print('smoke: PASS',flush=True)


def main():
    smoke(); started = datetime.now().astimezone().isoformat(timespec='seconds')
    d,m = inputs(); grid = Grid(d.static,9); rows,seconds = {},{}
    dem = d.static['dem']; lat,lon = (d.static['wrf_'+a+'s'] for a in ('lat','lon'))
    dy = 111195*np.diff(lat).mean(); dx = 111195*np.cos(np.deg2rad(lat.mean()))*np.diff(lon).mean()
    sky = np.mean(np.cos(horizons(dem,dy,dx))**2,axis=0)
    relief = np.abs(dem-grid.up(grid.down(dem[None,...,None]))[0,...,0])
    rough = 1 + relief/max(relief.mean(),1)
    regions = np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0 = setup(d,cut); ids = np.r_[tr,va]; n = len(tr)
        x,y,q,off,qy,qx = design(d,grid,tr,va,h)
        mu,sd = x.mean(0),x.std(0).clip(.03)
        pc = PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q = [pc.transform((a-mu)/sd)/pc.explained_variance_.clip(.01)**.5 for a in (x,q)]
        raw = bilinear(d.x[ids],d.static).astype(float)/S
        ax,_ = anomaly(raw,h[ids],n)
        ay,_ = anomaly(d.y[tr].astype(float)/S,h[tr],n)
        t = ax[...,1].mean((1,2)); t /= max(t[:n].std(),.01)
        night = sun(h[ids],lat.mean(),lon.mean()) < 0
        climate = np.stack([(d.y[tr[h[tr]%24==j],...,:2]/S[:2]).mean(0) for j in range(24)])
        ref,truth = reference(d,cut,m),d.y[va]; base = evaluate(ref,truth)
        rows[cut] = {'r28':dict(sse=base.tolist())}; seconds[cut] = {}

        def record(name,p,ch,tick,coarse=True):
            f = ref.astype(float); change = p-f[...,ch]
            f[...,ch] += .25*(grid.parts(change)[0] if coarse else change)
            f[...,0] = f[...,0].clip(0,100)
            ss = evaluate(f,truth); err = (f-truth)/S; c,v = grid.parts(err)
            rows[cut][name] = dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(v).sum()),
                                  regional=[np.square(err[:,regions==i]).sum((0,1)).tolist() for i in range(3)],
                                  episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name] = perf_counter()-tick

        rh,uv = slice(0,2),slice(2,4)
        for name,z in [('C09-relief',relief),('C09-sky',sky)]:
            tick = perf_counter()
            z = (z-z.mean())/max(z.std(),1e-8)
            f = ax[...,rh]/ax[:n,...,rh].std(0).clip(.02)
            geom = night[:,None,None]*z[None]
            design_rh = np.concatenate((f,.3*f*geom[...,None]),axis=-1).reshape(len(ids),-1,4)
            p = pixel_ridge(design_rh,ay[...,rh].reshape(n,-1,2),n)
            record(name,(p.reshape(len(va),*dem.shape,2)+climate[h[va]%24])*S[:2],rh,tick,False)

        def fem(terrain):
            w = rough if terrain else np.ones_like(rough)
            hy,hx = hats(w.mean(1),9),hats(w.mean(0),5)
            # Project the testable 9 km coarse residual, to keep the same target in both arms.
            cy = np.linalg.qr(qy.T@grid.py@grid.dy@hy)[0]
            cx = np.linalg.qr(qx.T@grid.px@grid.dx@hx)[0]
            z = Grid.apply(cy.T,cx.T,y.reshape(n,*grid.shape,2))
            return Grid.apply(cy,cx,ridge(x,z.reshape(n,-1),q).reshape(len(va),9,5,2)).reshape(len(va),-1)

        def stable(use_stability):
            b = stable_axes(x,y,use_stability)
            return ridge(x@b,y,q@b)

        arms = {**{f'B11-{k}':(lambda a=k:varying_gp(x,y,q,t[:n],t[n:],a)) for k in ('linear','additive','varying')},
                'H01-uniform':lambda:fem(False),'H01-adaptive':lambda:fem(True),
                'K12-pooled':lambda:stable(False),'K12-stable':lambda:stable(True),
                'D03-fixed':lambda:hinges(x,y,q,False),'D03-adaptive':lambda:hinges(x,y,q,True)}
        for name,fit in arms.items():
            tick = perf_counter()
            p = Grid.apply(qy,qx,fit().reshape(len(va),*grid.shape,2))*S[2:]
            record(name,off[...,uv]+p,uv,tick)
    p = {n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation3.json',dict(rows=rows,panel=p,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in p.items()},flush=True)


if __name__ == '__main__':
    main()
