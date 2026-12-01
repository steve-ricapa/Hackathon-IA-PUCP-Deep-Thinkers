"""Chronological coarse-wind pilot and paired training-size diagnostics."""
import argparse
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import CUTS, DEV, NS, S, load_prefix, read, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal
from train.agent_a.round28.baseline import baseline, path_for
from train.agent_a.round29.evaluate import metric, official
from train.agent_a.round30.causal import crop_mask, neighbors
from train.shared.geo import bilinear
from train.shared.data import split_indices
from .lineage import ROOT

EARLY = ('P0','E0','E1')
TEST_ARMS = ('invariant','trees')
CONTROLS = ('offset','ridge','pls','krr','near')


def ridge(x, y, q, invariant=False):
    xm, ym = x.mean(0), y.mean(0)
    x, yc = x-xm, y-ym
    a, b = x.T@x, x.T@yc
    a.flat[::len(a)+1] += len(x)*.05
    if invariant:
        i = len(x)//2
        da = x[:i].T@x[:i]/i-x[i:].T@x[i:]/(len(x)-i)
        db = x[:i].T@yc[:i]/i-x[i:].T@yc[i:]/(len(x)-i)
        factor = len(x)/max(np.trace(da.T@da)/len(da),1.)
        a += factor*(da.T@da); b += factor*(da.T@db)
    return (q-xm)@cho_solve(cho_factor(a),b)+ym


def regress(name, x, y, q):
    mu, sd = x.mean(0), x.std(0).clip(.03)
    x, q = (x-mu)/sd, (q-mu)/sd
    if name=='offset': return np.zeros((len(q),y.shape[1]))
    if name in ('ridge','invariant'): return ridge(x,y,q,name=='invariant')
    if name=='pls': return PLSRegression(n_components=12, scale=False).fit(x,y).predict(q)
    if name=='trees':
        return ExtraTreesRegressor(n_estimators=48,max_features=.3,min_samples_leaf=12,
                                   random_state=31,n_jobs=3).fit(x,y).predict(q)
    dist = cdist(q,x,'sqeuclidean')/x.shape[1]
    if name=='near':
        j = np.argsort(dist,axis=1,kind='stable')[:,:32]
        w = np.exp(-np.take_along_axis(dist,j,axis=1)/.5); w /= w.sum(1,keepdims=True)
        return np.einsum('nk,nkd->nd',w,y[j])
    if name!='krr': raise ValueError(name)
    g = np.exp(-.5*cdist(x,x,'sqeuclidean')/x.shape[1]); g.flat[::len(g)+1] += 1
    center = y.mean(0)
    return np.exp(-.5*dist)@cho_solve(cho_factor(g),y-center)+center


def duplicate_keep(y):
    """Keep the first of consecutive identical target fields, only in fit."""
    return np.r_[True, np.any(y[1:]!=y[:-1],axis=(1,2,3))]


def setup(d, k):
    tr, va = split_indices(d.times,*CUTS[k]); h = d.times.asi8//NS
    start = np.datetime64(CUTS[k][0],'h').astype('int64')
    tr = tr[h[tr]<start-24]
    return tr, va[h[va]%3==0], va, h, start


def design(d, grid, tr, va, h, absolute=False):
    h = h[:va[-1]+1]; clock = h%24
    x = d.x[:len(h),crop_mask(d.static)].astype('float64')/S
    aligned = bilinear(d.x[:len(h)], d.static).astype('float64')/S
    def clim(a): return np.stack([a[tr[clock[tr]==j]].mean(0) for j in range(24)])
    a = x-clim(x)[clock]
    j = neighbors(h,(0,-1,-2)); ok = j>=0
    lag = a[np.where(ok,j,np.arange(len(h))[:,None])]
    z = np.column_stack((lag.reshape(len(h),-1),ok[:,1:],np.sin(clock*np.pi/12),np.cos(clock*np.pi/12)))
    truth = d.y[tr].astype('float64')/S
    cy = np.stack([truth[clock[tr]==j].mean(0) for j in range(24)])
    off = aligned-clim(aligned)[clock]+cy[clock]
    # QR on the prolongation: use Euclidean pixels (official channel scaling) for training.
    qy, ry = np.linalg.qr(grid.py); qx, rx = np.linalg.qr(grid.px)
    uv = truth[...,2:] if absolute else truth[...,2:]-off[tr,...,2:]
    target = Grid.apply(ry,rx,grid.down(uv))
    return z[tr],target.reshape(len(tr),-1),z[va],off[va]*S,qy,qx


def forecast(d, grid, tr, va, h, names):
    x,y,q,off,qy,qx = design(d,grid,tr,va,h)
    out = {}
    for name in names:
        tick = perf_counter()
        coarse = Grid.apply(qy,qx,regress(name,x,y,q).reshape(len(va),*grid.shape,2))*S[2:]
        p = off.copy(); p[...,2:] += coarse
        out[name] = (p,coarse,perf_counter()-tick)
    return out


def fixed_curves(d, grid, tr, va, h, subsets):
    """Freeze prefix-only preprocessing across the paired size/proximity arms."""
    x,y,q,off,qy,qx = design(d,grid,tr,va,h)
    mu, sd=x.mean(0),x.std(0).clip(.03)
    x,q=(x-mu)/sd,(q-mu)/sd
    out={}
    for name,ids in subsets.items():
        j=np.searchsorted(tr,ids)
        np.testing.assert_array_equal(tr[j],ids)
        z=ridge(x[j],y[j],q)
        p=off.copy(); p[...,2:]+=Grid.apply(qy,qx,z.reshape(len(va),*grid.shape,2))*S[2:]
        out[name]=verify_field(grid,p,d.y[va])
    return out


def verify_field(grid,p,y):
    c,f = grid.parts((p[...,2:]-y[...,2:])/S[2:])
    return dict(sse=official(p,y).tolist(), coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()))


def episodes(new, old, h, start, size):
    code = (h-start)//size
    return [metric(new[code==b])['score']-metric(old[code==b])['score'] for b in np.unique(code)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--fixed-curves',action='store_true')
    args = parser.parse_args()
    if args.fixed_curves:
        t=perf_counter(); d=load_prefix(); grid=Grid(d.static,9); rows={}
        for k in (*EARLY,*DEV):
            tr,va,_,h,_=setup(d,k); n=len(tr)//2
            rows[k]=fixed_curves(d,grid,tr,va,h,dict(remote=tr[:n],recent=tr[-n:],full=tr))
            print(k,{m:round(metric(np.asarray(q['sse']))['score'],6) for m,q in rows[k].items()},flush=True)
        path=ROOT/'fixed-curves.json'
        if args.audit: numeric_equal(rows,read(path))
        else: write(path,rows)
        print('Fixed preprocessing',round(perf_counter()-t,2),peak_mib(),flush=True)
        return
    tick=perf_counter(); d=load_prefix(); grid=Grid(d.static,9); base,manifest=baseline(d)
    save=ROOT/'pilot.json'; rows={}; costs={}
    for k in EARLY:
        tr,va,all_va,h,start=setup(d,k); y=d.y[va]
        fits=forecast(d,grid,tr,va,h,(*CONTROLS,*TEST_ARMS))
        pred={n:verify_field(grid,p,y) for n,(p,_,_) in fits.items()}
        costs[k]={n:sec for n,(_,_,sec) in fits.items()}
        if k in base:
            b=base[k].base[va-all_va[0]]
            source=path_for(k); assert sha(source)==manifest['files'][k]
            with np.load(source,allow_pickle=False) as f:
                r10=f['r10'][va-all_va[0]]
            pred['r28']=verify_field(grid,b,y); pred['r10']=verify_field(grid,r10,y)
            for n,(p,_,_) in fits.items():
                candidate=b.copy(); candidate[...,2:] += .25*grid.parts(p[...,2:]-b[...,2:])[0]
                pred[n]['blend']=official(candidate,y).tolist()
                pred[n]['wins']={str(w):episodes(np.asarray(pred[n]['blend']),np.asarray(pred['r28']['sse']),h[va],start,w) for w in (24,72,168)}
        rows[k]=pred
    combined=lambda n,ks,f: metric(np.concatenate([rows[k][n][f] for k in ks]))
    panel={n:combined(n,EARLY,'sse') for n in (*CONTROLS,*TEST_ARMS)}
    blend={n:combined(n,EARLY[1:],'blend') for n in panel}
    r28=combined('r28',EARLY[1:],'sse')['score']
    control=max(panel[n]['score'] for n in CONTROLS)
    promoted=[n for n in TEST_ARMS if panel[n]['score']-control>.005 and blend[n]['score']>r28]
    selected=max(promoted,key=lambda n:blend[n]['score']) if promoted else None
    print('Early', {n:(round(m['score'],6),round(blend[n]['score']-r28,6)) for n,m in panel.items()}, 'survives', selected,flush=True)
    # Freeze before any historical evaluation of H1/H2. B's descriptive ridge uses a separate, fixed protocol.
    choice=ROOT/'selection.json'; spec=dict(selected=selected,control=control,r28=r28)
    if args.audit: numeric_equal(spec,read(choice))
    else: write(choice,spec)
    historical={}; curves={}
    for k in (*EARLY,*DEV):
        tr,va,all_va,h,start=setup(d,k); y=d.y[va]
        n=len(tr)//2; keep=duplicate_keep(d.y[tr]); no_gap=np.r_[False,np.diff(h[tr])==1]
        recipe=dict(remote=tr[:n],recent=tr[-n:],full=tr,dedup=tr[keep],gap_exclude=tr[no_gap])
        curves[k]={}
        for name,ids in recipe.items():
            p,_,_=forecast(d,grid,ids,va,h,('ridge',))['ridge']
            curves[k][name]=dict(n=len(ids),**verify_field(grid,p,y))
        if k in DEV and selected:
            p,_,_=forecast(d,grid,tr,va,h,(selected,))[selected]
            b=base[k].base[va-all_va[0]]; candidate=b.copy()
            candidate[...,2:] += .25*grid.parts(p[...,2:]-b[...,2:])[0]
            historical[k]=dict(pred=verify_field(grid,candidate,y),base=verify_field(grid,b,y))
        print(k,'curves', {n:round(metric(np.asarray(v['sse']))['score'],6) for n,v in curves[k].items()},flush=True)
    doc=dict(cuts=rows,panel=panel,blend=blend,selection=spec,curves=curves,historical=historical)
    if args.audit: numeric_equal(doc,read(save))
    else:
        write(save,doc); write(ROOT/'pilot-cost.json',dict(seconds=perf_counter()-tick,rss_mib=peak_mib(),fit_seconds=costs))


if __name__=='__main__':
    main()
