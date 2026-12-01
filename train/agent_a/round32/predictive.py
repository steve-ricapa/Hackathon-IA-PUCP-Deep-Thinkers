"""F01: linear predictive representation fitted on official prefix pairs."""
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, regress, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize


def latent(x,h):
    query=h+3; ix=np.searchsorted(h,query).clip(0,len(h)-1)
    valid=h[ix]==query; src=x[valid]; tar=x[ix[valid]]; clocks=h[valid]%24
    shuffled=tar.copy(); rng=np.random.default_rng(32)
    for hour in np.unique(clocks):
        j=np.flatnonzero(clocks==hour); shuffled[j]=tar[rng.permutation(j)]
    def axes(t):
        f,_,_=np.linalg.svd((src-src.mean(0)).T@(t-t.mean(0)),full_matrices=False)
        return f[:,:8]
    return axes(tar),axes(shuffled)


def main():
    d,m=inputs(); grid=Grid(d.static,9); rows={}; times={}
    for cut in CUTS:
        tick=perf_counter();tr,va,_,h,t0=setup(d,cut); x,y,q,off,qy,qx=design(d,grid,tr,va,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        xp=PCA(n_components=32,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        z,a=xp.transform((x-mu)/sd),xp.transform((q-mu)/sd); sd=z.std(0).clip(.1); z,a=z/sd,a/sd
        prior,shuffle=latent(z,h[tr]); arms={'pc8':np.eye(32)[:,:8],'predictive':prior,'shuffle':shuffle}
        ref=reference(d,cut,m); truth=d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}
        for name,b in arms.items():
            coef=regress('ridge',z@b,y,a@b)
            p=off.copy(); p[...,2:]+=Grid.apply(qy,qx,coef.reshape(len(va),*grid.shape,2))*S[2:]
            mix=ref.copy(); mix[...,2:]+=.25*grid.parts(p[...,2:]-ref[...,2:])[0]
            for label,x in [('direct',p),('blend',mix)]:
                ss=evaluate(x,truth); c,f=grid.parts((x[...,2:]-truth[...,2:])/S[2:]);
                rows[cut][f'{name}/{label}']=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(f).sum()),
                                                  episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
        times[cut]=perf_counter()-tick
    p={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'predictive.json',dict(rows=rows,panel=p,seconds=times)); print({n:round(v['score'],6) for n,v in p.items()},flush=True)


if __name__=='__main__':
    main()
