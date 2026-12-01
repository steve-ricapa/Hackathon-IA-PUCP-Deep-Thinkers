"""Matched-support contrasts; WRF used exclusively as training/evaluation labels."""
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.linalg import subspace_angles
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, ridge, setup
from .common import ROOT, evaluate, inputs, summarize


def match(x,q,h,g):
    dist=cdist(q,x,'sqeuclidean')/x.shape[1]
    dist[g[:,None]%24!=h[None,:]%24]=np.inf
    j=dist.argmin(1)
    return j, np.sqrt(dist[np.arange(len(q)),j])


def decomposition(old,new,a,b):
    """Exact symmetric two-factor terms on overlapping strata; remainder outside overlap."""
    total=new.mean(0)-old.mean(0)
    weight=np.zeros_like(total); conditional=weight.copy(); shared=0
    for k in np.union1d(a,b):
        p,q=a==k,b==k
        if p.any() and q.any():
            u,v=old[p].mean(0),new[q].mean(0); shared+=1
            weight+=(q.mean()-p.mean())*(u+v)/2
            conditional+=(q.mean()+p.mean())*(v-u)/2
    return dict(total=total.tolist(),support_mix=weight.tolist(),within=conditional.tolist(),
                unsupported=(total-weight-conditional).tolist(),shared=shared)


def main():
    tick=perf_counter(); d,_=inputs(); grid=Grid(d.static,9)
    pre,_,_,h,_=setup(d,'P0'); pre=pre[h[pre]%3==0]
    blocks=[pre]+[setup(d,k)[1] for k in ('P0','E0','E1')]
    # Blind deterministic equal-count coverage of each environment, not by error.
    n=min(map(len,blocks)); blocks=[a[np.linspace(0,len(a)-1,n,dtype=int)] for a in blocks]
    # Common training climate needs all 24 UTC hours, unlike the equal-n score support.
    tr=setup(d,'P0')[0]; all_ids=np.arange(len(d.x))
    x,_,q,off,qy,qx=design(d,grid,tr,all_ids,h)
    anchor=blocks[0]; mu,sd=q[anchor].mean(0),q[anchor].std(0).clip(.03)
    pca=PCA(n_components=12,random_state=32,svd_solver='randomized').fit((q[anchor]-mu)/sd)
    z=pca.transform((q-mu)/sd)/pca.explained_variance_.clip(.1)**.5
    r=grid.down((d.y-off)/S)
    r=(np.einsum('tijv->tv',r)/np.prod(grid.shape), r.reshape(len(r),-1))
    split=len(anchor)//2; _,cal=match(z[anchor[:split]],z[anchor[split:]],h[anchor[:split]],h[anchor[split:]])
    caliper=float(np.quantile(cal,.9)); rows={}
    for i,j in combinations(range(len(blocks)),2):
        a,b=blocks[i],blocks[j]; donor,dist=match(z[a],z[b],h[a],h[b]); good=dist<=caliper
        residual=r[0][b]-r[0][a[donor]]
        # Train ridge in standardized low-dimensional inputs; predict coarse residual.
        coeff=ridge(z[a],r[1][a],z[b]).reshape(len(b),*grid.shape,4)
        pred=off[b]+grid.up(coeff)*S
        full=evaluate(pred,d.y[b]); score=summarize([full]); flat=evaluate(off[b],d.y[b])
        u,v=[(z[g]-z[g].mean(0)).T@(r[1][g]-r[1][g].mean(0))/len(g) for g in (a,b)]
        ua,sa,_=np.linalg.svd(u,full_matrices=False); ub,sb,_=np.linalg.svd(v,full_matrices=False)
        # Error contrast versus offset, stratified by distance to source and hour.
        strata=h[b]%24+24*(~good)
        rows[f'{i}->{j}']=dict(score=score,offset=summarize([flat]),coverage=float(good.mean()),
                              distance=float(np.median(dist)), donors=int(len(np.unique(donor))),
                              matched_mean=(residual[good].mean(0)*S).tolist() if good.any() else None,
                              matched_sd=(residual[good].std(0)*S).tolist() if good.any() else None,
                              all_mean=(residual.mean(0)*S).tolist(), all_sd=(residual.std(0)*S).tolist(),
                              angles=np.rad2deg(subspace_angles(ua[:,:4],ub[:,:4])).tolist(), spectrum=[sa.tolist(),sb.tolist()],
                              _error=full, _strata=strata)
    for i in range(2):
        near,far=rows[f'{i}->{i+1}'],rows[f'{i}->3']
        far['decomposition_near_to_far']=decomposition(near['_error']/2450/S**2,far['_error']/2450/S**2,
                                                        near['_strata'],far['_strata'])
    for row in rows.values():
        del row['_error'],row['_strata']
    write(ROOT/'shift.json',dict(n=n,caliper=caliper,rows=rows,seconds=perf_counter()-tick))
    print(n,round(caliper,3),{k:(round(v['score']['score'],6),round(v['coverage'],2)) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    main()
