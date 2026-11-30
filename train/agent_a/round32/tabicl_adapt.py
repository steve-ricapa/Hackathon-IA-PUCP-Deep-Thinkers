"""G09: offline TabICLv2 head adaptation on an explicitly purged inner split."""
from datetime import datetime
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA

from train.agent_a.round16.operators import Grid
from train.agent_a.round27.baseline import S, write
from train.agent_a.round31.pilot import design, episodes, setup
from .common import CUTS, ROOT, evaluate, inputs, reference, summarize
from .continuation8 import fit


def split(tr,h):
    v=tr[-40:]; a=tr[h[tr]<h[v[0]]-24][-144:]
    assert len(a)==144 and h[v[0]]-h[a[-1]]>24
    return a,v


def main():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    sys.path.insert(0,str(ROOT/'tabicl22'))
    from tabicl import FinetunedTabICLRegressor, TabICLRegressor
    torch.set_num_threads(2); started=datetime.now().astimezone().isoformat(timespec='seconds')
    ckpt=Path('.private/experiments/round31/public/tabicl-regressor-v2-20260212.ckpt')
    with ckpt.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'
    d,m=inputs(); grid=Grid(d.static,9); rows,seconds,changed={},{},{}
    dem=d.static['dem']; region=np.digitize(dem,np.quantile(dem,[1/3,2/3]))
    for cut in CUTS:
        tr,va,_,h,t0=setup(d,cut); tr,inner=split(tr,h); ids=np.r_[inner,va]
        x,y,q,off,qy,qx=design(d,grid,tr,ids,h)
        mu,sd=x.mean(0),x.std(0).clip(.03)
        p=PCA(16,random_state=32,svd_solver='randomized').fit((x-mu)/sd)
        x,q=[(p.transform((v-mu)/sd)/p.explained_variance_.clip(.01)**.5).astype(np.float32) for v in (x,q)]
        p=PCA(1,random_state=32,svd_solver='randomized').fit(y); uv=grid.down((d.y[inner]-off[:len(inner)])/S)[...,2:]
        yt=Grid.apply(qy.T@grid.py,qx.T@grid.px,uv).reshape(len(inner),-1)
        sc=p.explained_variance_.clip(.0001)**.5; ya=(p.transform(y)/sc).ravel(); yv=(p.transform(yt)/sc).ravel()
        qv,q=q[:len(inner)],q[len(inner):]; off=off[len(inner):]
        ref,truth=reference(d,cut,m),d.y[va]; base=evaluate(ref,truth); rows[cut]={'r28':dict(sse=base.tolist())}; seconds[cut]={}
        kwargs=dict(device='cpu',model_path=ckpt,allow_auto_download=False,random_state=32)
        for name in ('ridge','frozen','adapted'):
            tick=perf_counter(); est=None
            if name=='ridge': pred=fit(x,ya,q)
            elif name=='frozen':
                frozen=TabICLRegressor(n_estimators=1,**kwargs).fit(x,ya); est=frozen
            else:
                est=FinetunedTabICLRegressor(epochs=3,time_limit=35,amp=False,freeze_col=True,freeze_row=True,
                    n_estimators_finetune=1,n_estimators_validation=1,n_estimators_inference=1,max_data_size=200,
                    **kwargs).fit(x,ya,X_val=qv,y_val=yv)
                a,b=frozen.model_.state_dict(),est.model_.state_dict()
                assert a.keys()==b.keys(); changed[cut]=sum(not torch.equal(a[k],b[k]) for k in a)
            if est is not None:
                pred=est.predict(q); single=est.predict(q[:1]); shuffled=est.predict(q[::-1].copy())[::-1]
                # If the backend is not query invariant, use isolated predictions.
                if not (np.allclose(pred[:1],single,atol=1e-5,rtol=1e-6) and np.allclose(pred,shuffled,atol=1e-5,rtol=1e-6)):
                    pred=np.array([est.predict(v[None])[0] for v in q]); print(name,cut,'row-wise fallback',flush=True)
            u=p.inverse_transform(pred[:,None]*sc)
            z=off[...,2:]+Grid.apply(qy,qx,u.reshape(len(va),*grid.shape,2))*S[2:]
            f=ref.astype(float); f[...,2:]+=.25*grid.parts(z-f[...,2:])[0]
            ss=evaluate(f,truth); err=(f-truth)/S; c,g=grid.parts(err)
            rows[cut][name]=dict(sse=ss.tolist(),coarse=float(np.square(c).sum()),fine=float(np.square(g).sum()),
                                 regional=[np.square(err[:,region==i]).sum((0,1)).tolist() for i in range(3)],
                                 episodes={w:episodes(ss,base,h[va],t0,w) for w in (24,72,168)})
            seconds[cut][name]=perf_counter()-tick
    panel={n:summarize([rows[k][n]['sse'] for k in CUTS]) for n in rows['E0']}
    write(ROOT/'tabicl_adapt.json',dict(rows=rows,panel=panel,seconds=seconds,changed=changed,started=started,
                                        finished=datetime.now().astimezone().isoformat(timespec='seconds')))
    print({k:round(v['score'],9) for k,v in panel.items()},changed,flush=True)


if __name__=='__main__':
    main()
