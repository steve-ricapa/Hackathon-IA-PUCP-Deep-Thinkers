"""H0: conservative R16 split and paired error budget on R27, no tuning."""
from time import perf_counter

import numpy as np

from train.agent_a.round16.operators import Grid
from train.shared.geo import bilinear
from .baseline import DEV, S, bank_stats, compare, score_mask, stats
from .evaluate import report_file, result


def budget(bank):
    static=bank['C0'].static; out={}
    for km in (9,15,27):
        grid=Grid(static,km); a={}; f={}; raw=np.zeros((4,2))
        for k in DEV:
            b=bank[k]; e=b.y[...,2:]-b.base[...,2:]; c,d=grid.parts(e); m=score_mask(b.times)
            np.testing.assert_allclose(grid.down(d),0,atol=1e-12)
            raw+=np.array([np.square(v[m]).sum((0,1,2)) for v in (e,c,d)]+[2*(c[m]*d[m]).sum((0,1,2))]); a[k]=b.base.copy(); f[k]=b.base.copy()
            a[k][...,2:]+=c; f[k][...,2:]+=d
        np.testing.assert_allclose(raw[0],raw[1:].sum(0),rtol=1e-8)
        out[km]=dict(kind='ORACLE',uses_eval_wrf=True,eligible_for_promotion=False,
                     sse=raw.tolist(),normalized_sse_fractions=((raw/S[2:]**2).sum(1)/(raw[0]/S[2:]**2).sum()).tolist(),
                     coarse=result(bank,a,'ORACLE'),fine=result(bank,f,'ORACLE'),spacing=grid.spacing)
    return out


def summarize(e):
    z=e.reshape(-1,4); return dict(n=len(z),sse=np.square(z).sum(0).tolist())


def corr(a,b):
    a=a.reshape(-1,a.shape[-1]); b=b.reshape(-1,b.shape[-1]); a=a-a.mean(0); b=b-b.mean(0)
    return ((a*b).sum(0)/np.sqrt(np.square(a).sum(0)*np.square(b).sum(0)).clip(1e-15)).tolist()


def h0(bank,hist,r14,prefix,audit=False):
    tick=perf_counter(); ctl=bank_stats(bank); s=bank['C0'].static; dem=s['dem']; lat=s['gfs_lats']; lon=s['gfs_lons']
    native=(2*lat[:,None]+lon)[None,...,None]
    np.testing.assert_allclose(bilinear(native,s)[0,...,0],2*np.clip(s['wrf_lats'],lat[-1],lat[0])[:,None]+np.clip(s['wrf_lons'],lon[0],lon[-1]),atol=5e-5)
    diag={}
    for k in DEV:
        b=bank[k]; m=score_mask(b.times); e=(b.y-b.base)[m]; t=b.times[m]; h=b.hours[m]; wind=np.hypot(b.gfs[m,...,2],b.gfs[m,...,3]).mean((1,2)); uu=e[...,2:]; worst=np.square(uu).sum(-1); q=np.quantile(worst,.95)
        def groups(z): return {str(i):summarize(e[z==i]) for i in np.unique(z)}
        dd={str(j):[corr(uu[:,:-j],uu[:,j:]),corr(uu[:,:,:-j],uu[:,:,j:])] for j in (1,3,5,9)}
        temporal={}
        for n in (3,6,12,24,48,72):
            loc=np.searchsorted(h,h-n).clip(0,len(h)-1); ok=h[loc]==h-n
            temporal[n]=dict(n=int(ok.sum()),corr=corr(uu[ok],uu[loc[ok]]),energy_corr=corr(worst[ok].mean((1,2))[:,None],worst[loc[ok]].mean((1,2))[:,None]))
        diag[k]=dict(utc=groups(t.hour),episodes={str(n):groups((h-int(t[0].normalize().timestamp()/3600))//n) for n in (24,48,72)},
                     region={str(i):summarize(v) for i,v in enumerate(np.array_split(e,3,axis=2))},
                     elevation={str(i):summarize(e[:,a]) for i,a in enumerate((dem<3000,(dem>=3000)&(dem<4300),dem>=4300))},
                     gfs_speed=groups(np.digitize(wind,[2,4,6])), worst5_wind_sse=float(worst[worst>=q].sum()/worst.sum()),
                     error_magnitude={str(i):summarize(e[a]) for i,a in enumerate((worst<1,(worst>=1)&(worst<4),(worst>=4)&(worst<16),worst>=16))},
                     spatial_corr_north_east=dd,temporal_corr=temporal)
    oracle=budget(bank); ref={k:stats(hist[k],bank[k].fold) for k in DEV}
    r=report_file('baseline',dict(control=compare(ctl,ctl),r17=compare(ref,ref),prefix_sha256=prefix,
                  early={k:compare(bank_stats(bank,[k]),bank_stats(bank,[k]))['pooled'] for k in ('P0','E0','E1')},budget=oracle,diagnostics=diag),audit,perf_counter()-tick)
    print('H0',r['control']['pooled'],flush=True)
    for k,z in r['budget'].items(): print(k,z['normalized_sse_fractions'],z['coarse']['delta'],z['fine']['delta'],flush=True)
    return r
