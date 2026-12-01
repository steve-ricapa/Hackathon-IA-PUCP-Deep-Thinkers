"""R32: early diagnostic panel. No candidate selection or reweighting."""
from datetime import datetime
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from train.agent_a.round27.baseline import sha, write
from train.agent_a.round28.baseline import path_for
from train.agent_a.round31.pilot import setup
from train.shared.geo import bilinear
from .common import CUTS, ROOT, evaluate, inputs, summarize


def bins(prefix,query):
    lo,hi=np.quantile(prefix,[.01,.99],axis=0)
    return np.count_nonzero((query<lo)|(query>hi),axis=1)


def slope(t,g,z):
    """Partial coefficient of centered DEM after regression on aligned GFS T."""
    t=t.reshape(len(t),-1); g=g.reshape(len(g),-1); z=z.ravel()
    g=g-g.mean(1,keepdims=True); t=t-t.mean(1,keepdims=True)
    orth=z-g*((g@z)/np.square(g).sum(1).clip(1e-12))[:,None]
    return np.einsum('tp,tp->t',t,orth)/np.square(orth).sum(1).clip(1e-12)


def summarize_mask(ss, flag):
    return summarize([ss[flag]]) if flag.any() else None


def variogram(z,r,h,dist_limits,origin):
    lag=h[:,None]-h[None,:]; upper=(lag>0)&(lag%24==0)
    distance=cdist(z,z,'sqeuclidean')/z.shape[1]
    rows={}; week=(h-origin)//168
    for a,b in ((24,72),(96,168)):
        ok=upper&(lag>=a)&(lag<=b)
        for name,sel in [('near',distance<=dist_limits[0]),('far',distance>=dist_limits[1])]:
            i,j=np.where(ok&sel); sq=.5*np.square(r[i]-r[j]); omitted={}
            for w in np.unique(week):
                mask=(week[i]!=w)&(week[j]!=w)
                omitted[int(w)]=sq[mask].mean(0).tolist() if mask.any() else None
            rows[f'{a}-{b}/{name}']=dict(n=len(i),donors=len(np.unique(j)),
                                        semi=sq.mean(0).tolist() if len(i) else None, leave_week=omitted)
    return rows


def smoke():
    x=np.arange(16.).reshape(4,2,2); z=np.array([[-1.,0.],[1.,0.]])
    np.testing.assert_allclose(slope(2*z+3*x,x,z),2)
    np.testing.assert_array_equal(bins(np.zeros((4,2)),np.array([[1,0],[0,0]])),[1,0])
    out=variogram(np.ones((5,3)),np.arange(5.)[:,None],np.arange(5)*24,[1,2],0)
    assert out['24-72/near']['n']==9 and out['24-72/far']['n']==0
    print('smoke: PASS',flush=True)


def main():
    smoke(); started=datetime.now().astimezone().isoformat(timespec='seconds')
    d,m=inputs(); rows={}; cost={}
    g=bilinear(d.x,d.static); x=d.x.reshape(len(d.x),-1).astype(float)
    z=(d.static['dem']-d.static['dem'].mean())/1000
    speed=np.hypot(g[...,2],g[...,3]).mean((1,2))
    rh=g[...,0].mean((1,2)).astype(float)
    for cut in CUTS:
        tr,va,block,h,t0=setup(d,cut); rows[cut]={}; cost[cut]={}
        assert np.all(np.diff(h)>0)
        tick=perf_counter()
        historic=tr[(h[tr]>=h[tr[-1]]-167)&(h[tr]%3==0)]
        train=tr[h[tr]<h[historic[0]]-24]
        n=len(train)//2; cls_train=np.r_[train[:n],train[-n:]]
        yy=np.r_[np.zeros(n),np.ones(n)]; mu,sd=x[cls_train].mean(0),x[cls_train].std(0).clip(.03)
        p=PCA(12,random_state=32,svd_solver='randomized').fit((x[cls_train]-mu)/sd)
        fitted=LogisticRegression(max_iter=200).fit(p.transform((x[cls_train]-mu)/sd),yy)
        v=va[h[va]<t0+168]; ids=np.r_[historic,v]
        odds=fitted.decision_function(p.transform((x[ids]-mu)/sd)); probability=fitted.predict_proba(p.transform((x[ids]-mu)/sd))[:,1]
        actual=np.r_[np.zeros(len(historic)),np.ones(len(v))]
        rows[cut]['A04']=dict(sizes=[len(historic),len(v)],auc=roc_auc_score(actual,odds),
                              median_odds=[float(np.exp(np.median(k))) for k in (odds[:len(historic)],odds[len(historic):])],
                              brier=float(np.mean(np.square(actual-probability))),constant_brier=.25)
        cost[cut]['A04']=perf_counter()-tick

        tick=perf_counter()
        mu,sd=x[tr].mean(0),x[tr].std(0).clip(.03)
        p=PCA(12,random_state=32,svd_solver='randomized').fit((x[tr]-mu)/sd)
        xp=p.transform((x-mu)/sd)/p.explained_variance_.clip(.01)**.5
        k=bins(xp[tr],xp[va]); path=path_for(cut)
        assert sha(path)==m['files'][cut]
        with np.load(path,allow_pickle=False) as b:
            np.testing.assert_array_equal(b['time'],d.times[block].asi8)
            sse={name:evaluate(b[name][va-block[0]],d.y[va]) for name in ('r3','r8','r10','r17')}
        rows[cut]['A07']={name:{str(i):summarize_mask(ss,j) for i,j in enumerate((k==0,k==1,k>=2))} for name,ss in sse.items()}
        cost[cut]['A07']=perf_counter()-tick

        tick=perf_counter()
        force=slope(d.y[tr,...,1],g[tr,...,1],z); target=slope(d.y[va,...,1],g[va,...,1],z)
        perhour=np.stack([force[h[tr]%24==j].mean() for j in range(24)])[h[va]%24]
        loss=np.column_stack(((target-force.mean())**2,(target-perhour)**2)); week=(h[va]-t0)//168
        rows[cut]['A08']=dict(slope_fit=float(force.mean()),slope_eval=float(target.mean()),
                              mse=loss.mean(0).tolist(),weekly_mse=[loss[week==i].mean(0).tolist() for i in np.unique(week)])
        cost[cut]['A08']=perf_counter()-tick

        tick=perf_counter()
        delta=np.r_[np.nan,np.where(np.diff(h)==1,np.abs(np.diff(rh)),np.nan)]
        uv=speed[va]>np.quantile(speed[tr],.9); good=np.isfinite(delta[va]); humid=delta[va]>np.nanquantile(delta[tr],.9)
        sr=sse['r17']
        rows[cut]['A09']={name:dict(metric=summarize_mask(sr,j),sse_fraction=(sr[j].sum(0)/sr.sum(0)).tolist())
                          for name,j in [('wind',uv),('not-wind',~uv),('humid',humid),('not-humid',good&~humid),('missing',~good)]}
        cost[cut]['A09']=perf_counter()-tick

        tick=perf_counter()
        ix=tr[h[tr]%3==0]; dt=h[ix,None]-h[ix][None,:]
        ds=cdist(xp[ix],xp[ix],'sqeuclidean')/xp.shape[1]
        lim=np.quantile(ds[(dt>=24)&(dt<=168)&(dt%24==0)],[.25,.75])
        residual=(d.y[va]-g[va]).mean((1,2),dtype=float)
        rows[cut]['A10']=dict(limits=lim.tolist(),strata=variogram(xp[va],residual,h[va],lim,t0))
        cost[cut]['A10']=perf_counter()-tick
    write(ROOT/'continuation6.json',dict(rows=rows,seconds=cost,started=started,
                                         finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print('A04–A10: five diagnostic contrasts written',flush=True)


if __name__=='__main__':
    main()
