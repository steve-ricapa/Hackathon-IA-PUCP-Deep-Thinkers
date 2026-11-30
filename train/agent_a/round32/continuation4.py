"""R32 block 4: thermal coupling, auxiliary contrasts and adaptive penalties."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, ridge, setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation import anomaly, output_metric_ridge
from .terrain import laplacian, local_fit
from .transport import es


def memory(x,h,transfer):
    out = x.copy()
    for i in range(1,len(h)):
        if h[i] == h[i-1]+1:
            out[i] = .35*x[i] + .65*(transfer@out[i-1])
    return out


def contrasts(dem, terrain):
    sy,sx = dem.shape
    index = np.arange(dem.size).reshape(dem.shape)
    rows = []
    for slab in np.array_split(index,5):
        ids = slab.ravel()
        value = dem.flat[ids] if terrain else (ids%sx)
        j = ids[np.argsort(value,kind='stable')]
        count = len(j)//4
        row = np.zeros(sy*sx); row[j[:count]] = -1/count; row[j[-count:]] = 1/count
        rows.append(row)
    return np.stack(rows)


def ard(x,y,q,grouped):
    xm,ym = x.mean(0),y.mean(0); x,y = x-xm,y-ym
    d = x.shape[1]; cov = x.T@x; rhs = x.T@y; eye = np.eye(d)
    groups = np.arange(d)//(d//4) if grouped else np.zeros(d,dtype=int)
    scale = max(np.square(y).mean(),1e-12)
    noise = scale; variance = np.full(d,scale/d)
    for _ in range(20):
        f = cho_factor(cov/noise + np.diag(1/variance))
        sigma = cho_solve(f,eye); coef = cho_solve(f,rhs/noise)
        post = np.square(coef).mean(1)+sigma.diagonal()
        for group in np.unique(groups):
            mask = groups==group
            variance[mask] = np.clip(post[mask].mean(),scale*1e-5,scale*10)
        noise = max(np.square(y-x@coef).mean()+np.trace(cov@sigma)/len(x),scale*.01)
    return (q-xm)@coef+ym, variance


def curved(x,y,q,penalize):
    knots = np.quantile(x,[.1,.5,.9],axis=0).T
    def expand(a): return np.maximum(a[...,None]-knots,0).reshape(len(a),-1)
    # Perturb along the radial direction, using training states only.
    a = expand(x); side = (expand(1.15*x)+expand(.85*x)-2*a)/.15**2
    mu,sd = a.mean(0),a.std(0).clip(.03); side /= sd
    z = np.c_[x-x.mean(0),(a-mu)/sd]; v = np.c_[q-x.mean(0),(expand(q)-mu)/sd]
    g = side.T@side; g *= g.shape[0]/max(np.trace(g),1e-12)
    if not penalize: g = np.eye(len(g))
    pen = .05*np.eye(z.shape[1]); pen[x.shape[1]:,x.shape[1]:] += .2*g
    ym = y.mean(0)
    return v@cho_solve(cho_factor(z.T@z + len(z)*pen),z.T@(y-ym))+ym


def smoke():
    x = np.arange(12.).reshape(6,2); h = [0,1,2,5,6,7]; w = np.array([[.9,.1],[.1,.9]])
    z = memory(x,h,w)
    np.testing.assert_array_equal(memory(x[:4],h[:4],w),z[:4]); np.testing.assert_array_equal(z[3],x[3])
    np.testing.assert_allclose(memory(np.ones_like(x),h,w),1)
    np.testing.assert_allclose(contrasts(np.arange(100.).reshape(10,10),True).sum(1),0,atol=1e-14)
    rng = np.random.default_rng(32); x,y,q = rng.normal(size=(32,8)),rng.normal(size=(32,4)),rng.normal(size=(6,8))
    z,v = ard(x,y,q,True); assert np.all(v>0) and np.isfinite(z).all()
    np.testing.assert_allclose(z[:1],ard(x,y,q[:1],True)[0])
    np.testing.assert_allclose(curved(x,y,q,True)[:1],curved(x,y,q[:1],True))
    print('smoke: PASS',flush=True)


def main():
    smoke(); started = datetime.now().astimezone().isoformat(timespec='seconds')
    d,m = inputs(); grid = Grid(d.static,9); rows,seconds = {},{}
    dem = d.static['dem']; cm = grid.down(dem[None,...,None])[0,...,0]
    mat = laplacian(cm,True); transfer = np.eye(len(mat))-.3*mat/max(mat.diagonal())
    region = np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0 = setup(d,cut); ids = np.r_[tr,va]; n=len(tr)
        _,y,_,off,qy,qx = design(d,grid,tr,va,h)
        raw = d.x[:va[-1]+1]; aligned = bilinear(raw,d.static).astype(float)
        clock = h[:len(aligned)]%24
        cl = np.stack([aligned[tr[clock[tr]==j]].mean(0) for j in range(24)])
        a = aligned-cl[clock]
        coarse = grid.down(a[...,1:2]).reshape(len(a),-1)
        ref,truth = reference(d,cut,m),d.y[va]; base = evaluate(ref,truth)
        rows[cut] = {'r28':dict(sse=base.tolist())}; seconds[cut] = {}
        rh,uv = slice(0,2),slice(2,4)

        def record(name,p,ch,tick,coarse_only):
            f = ref.astype(float); delta = p-f[...,ch]
            f[...,ch] += .25*(grid.parts(delta)[0] if coarse_only else delta)
            f[...,0] = f[...,0].clip(0,100)
            ss = evaluate(f,truth); err = (f-truth)/S; c,v = grid.parts(err)
            rows[cut][name] = dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(v).sum()),
                                  regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                  episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name] = perf_counter()-tick

        ty = d.y[tr,...,1:2].astype(float)
        vapor_y = d.y[tr,...,0:1]*es(ty)/100
        vapor_x = aligned[...,0:1]*es(aligned[...,1:2])/100
        yt,_ = anomaly(ty,h[tr],n)
        climatology = lambda z: np.stack([z[h[tr]%24==j].mean(0) for j in range(24)])[h[va]%24]
        vy,_ = anomaly(vapor_y,h[tr],n)
        vx,_ = anomaly(vapor_x[ids],h[ids],n)
        dyn,temp = None,None
        for name,w in [('C10-local',np.eye(len(mat))),('C10-coupled',transfer)]:
            tick = perf_counter()
            dyn = grid.up(memory(coarse,h[:len(coarse)],w)[ids].reshape(len(ids),*grid.shape,1))
            f = np.concatenate((a[ids,...,1:2],dyn),axis=-1).reshape(len(ids),-1,2)
            temp = local_fit(f[:n],yt[:n].reshape(n,-1,1),f[n:],[0,1]).reshape(len(va),*dem.shape,1)+climatology(ty)
            record(name,temp,slice(1,2),tick,False)
        for name,thermal in [('K08-current',a[ids,...,1:2]),('K08-coupled',dyn)]:
            tick = perf_counter()
            f = np.concatenate((vx,a[ids,...,2:4],thermal),axis=-1).reshape(len(ids),-1,4)
            vp = local_fit(f[:n],vy.reshape(n,-1,1),f[n:],[0,1,2,3]).reshape(len(va),*dem.shape,1)+climatology(vapor_y)
            record(name,np.concatenate((100*vp/es(temp),temp),axis=-1),rh,tick,False)

        f,_ = anomaly(raw[ids].astype(float)/S,h[ids],n)
        features = []
        for j in range(4):
            z = f[...,j].reshape(len(ids),-1); z /= z[:n].std(0).clip(.02)
            p = PCA(n_components=8,random_state=32,svd_solver='randomized').fit(z[:n])
            features.append(p.transform(z)/p.explained_variance_.clip(.01)**.5)
        z = np.column_stack(features); x,q = z[:n],z[n:]
        basis = Grid.apply(np.linalg.inv(qy.T@grid.py),np.linalg.inv(qx.T@grid.px),
                           np.eye(y.shape[1]).reshape(y.shape[1],*grid.shape,2)).reshape(y.shape[1],-1,2)
        def auxiliary(terrain):
            operator = (contrasts(cm,terrain)@basis).reshape(y.shape[1],-1)
            return output_metric_ridge(x,y,q,operator,1)
        arms = {'F08-ridge':lambda:ridge(x,y,q),'F08-coordinate':lambda:auxiliary(False),'F08-terrain':lambda:auxiliary(True),
                'D09-common':lambda:ard(x,y,q,False)[0],'D09-ARD':lambda:ard(x,y,q,True)[0],
                'I08-isotropic':lambda:curved(x,y,q,False),'I08-curvature':lambda:curved(x,y,q,True)}
        for name,fit in arms.items():
            tick = perf_counter()
            p = Grid.apply(qy,qx,fit().reshape(len(va),*grid.shape,2))*S[2:]
            record(name,off[...,uv]+p,uv,tick,True)
    panel = {n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'continuation4.json',dict(rows=rows,panel=panel,seconds=seconds,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({n:round(v['score'],9) for n,v in panel.items()},flush=True)


if __name__ == '__main__':
    main()
