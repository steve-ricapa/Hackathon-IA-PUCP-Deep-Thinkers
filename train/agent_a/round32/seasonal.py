"""Forward comparison of additive and varying-coefficient operators."""
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, regress, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def solar_angles(h, lat, lon):
    """Approximate geometric solar elevation sine, not measured irradiance."""
    t = np.asarray(h).astype('datetime64[h]')
    day = (t.astype('datetime64[D]')-t.astype('datetime64[Y]')).astype(int)+1
    gamma = 2*np.pi/365*(day-1+(h%24-12)/24)
    dec = (.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)
           -.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)
           -.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma))
    eq = 229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)
                  -.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    angle = np.deg2rad((h%24-12)*15+lon+eq/4)
    lat = np.deg2rad(lat)
    s=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(angle)
    east=-np.cos(dec)*np.sin(angle)
    north=np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(angle)
    return np.arcsin(s.clip(-1,1)), np.arctan2(east,north)


def sun(h, lat, lon):
    return np.sin(solar_angles(h,lat,lon)[0])


def operator(x, y, q, z=None, u=None, varying=False):
    if z is not None:
        x, q = np.c_[x,z], np.c_[q,u]
        if varying:
            x, q = np.c_[x,(x[:,:-z.shape[1],None]*z[:,None,:]).reshape(len(x),-1)*.3], np.c_[q,(q[:,:-u.shape[1],None]*u[:,None,:]).reshape(len(q),-1)*.3]
    # Explicit prior on interaction coefficients: do not rescale after expansion.
    from train.agent_a.round31.pilot import ridge
    return ridge(x,y,q)


def main():
    d,m = inputs(); grid = Grid(d.static,9); rows={}; seconds={}
    for k in CUTS:
        tick=perf_counter(); tr,va,_,h,t0=setup(d,k)
        x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        pca=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        a,b=pca.transform((x-mu)/sd),pca.transform((q-mu)/sd)
        scale=a.std(0).clip(.1); a,b=a/scale,b/scale
        s=sun(h,d.static['wrf_lats'].mean(),d.static['wrf_lons'].mean())
        date=(h-h[tr].mean())/(np.ptp(h[tr])/2)
        clock=(h%24)*np.pi/12
        design_mod={'trend':date.clip(-1.25,1.25)[:,None], 'solar':s[:,None],
                    'diurnal':np.column_stack((date.clip(-1.25,1.25)*np.sin(clock), date.clip(-1.25,1.25)*np.cos(clock)))}
        targets={'fixed':operator(a,y,b), 'krr32':regress('krr',a,y,b)}
        for n, z in design_mod.items():
            z=(z-z[tr].mean(0))/z[tr].std(0).clip(.05)
            for varying in (False,True):
                targets[n+('-interaction' if varying else '-additive')]=operator(a,y,b,z[tr],z[va],varying)
        ref=reference(d,k,m); truth=d.y[va]
        rows[k]={'r28':{'sse':evaluate(ref,truth).tolist()}}
        for n,target in targets.items():
            field=off.copy(); field[...,2:] += Grid.apply(qy,qx,target.reshape(len(va),*grid.shape,2))*S[2:]
            blend=ref.copy(); blend[...,2:] += .25*grid.parts(field[...,2:]-ref[...,2:])[0]
            for label,p in [('direct',field),('blend',blend)]:
                err=(p[...,2:]-truth[...,2:])/S[2:]; c,f=grid.parts(err)
                ss=evaluate(p,truth); base=np.asarray(rows[k]['r28']['sse'])
                rows[k][f'{n}/{label}']=dict(sse=ss.tolist(), coarse=float(np.square(c).sum()), fine=float(np.square(f).sum()),
                                            episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
        seconds[k]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'seasonal.json',dict(rows=rows,panel=panel,seconds=seconds))
    print({n:round(v['score'],6) for n,v in panel.items()},flush=True)


if __name__=='__main__':
    main()
