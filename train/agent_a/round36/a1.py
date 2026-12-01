"""Paired coarse directional loss inside the native frozen-encoder A1 wind head."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round35.diagnostics import synthesis,metrics,UV
from train.agent_a.round35.run import load_panel,E0,E1
from .data import digest
from .models import MID,PURGE
from .run import write


def fit(x,resid,y,weight):
    """Normal equations for 65 coefficients per channel, ridge about old head."""
    f=x.reshape(-1,x.shape[-1]); r=resid.reshape(-1,2); z=y.reshape(-1,2)
    n=len(f); w=np.broadcast_to(np.eye(2),(n,2,2)).copy()
    speed=np.linalg.norm(z,axis=-1); u=z[:,::-1]*[-1,1]/np.maximum(speed[:,None],1e-12)
    u*=speed[:,None]>=.3; u*=UV  # convert tangential loss to normalized-vector coordinates
    w+=weight*u[...,None]*u[:,None,:]/np.mean(UV**2)
    G=np.concatenate([np.concatenate([f.T@(f*w[:,i,j,None])/n for j in range(2)],axis=1) for i in range(2)],axis=0)
    b=(f.T@np.einsum('nij,nj->ni',w,r)/n).T.ravel(); lam=np.tile(np.maximum(np.mean(f*f,0),1e-5)*.30,2)
    return np.linalg.solve(G+np.diag(lam),b).reshape(2,-1).T


def experiment():
    import torch
    import pandas as pd
    from train.shared.geo import bilinear
    from train.shared.preprocess import Normalizer,temporal_windows
    from train.shared.starter import StarterCNN
    torch.set_num_threads(2); tick=perf_counter()
    t,x,y,s,ids,b28=load_panel(True); T=t[ids]; g=Grid(s,9)
    root=Path('.private/experiments/round10'); db=json.loads((root/'research_state.json').read_text(encoding='utf-8'))['completed']; key='direct/a1/tail/21/0/E0'
    row=db[key]; a=row['variants']['e21']; paths={k:Path(v['path']) for k,v in a.items() if k in ('checkpoint','normalizer','prediction')}
    for k,p in paths.items():
        if digest(p)!=a[k]['sha256']: raise ValueError(f'A1 hash mismatch: {k}')
    if row['bounds']!=['2024-04-07','2024-04-21'] or row['train_hours']!=int((t<E0).sum()): raise ValueError('A1 prefix mismatch')
    with np.load(paths['normalizer'],allow_pickle=False) as f:
        n=Normalizer(*(f[k] for k in ('x_mean','x_sd','clim','anom_sd'))); gfs_cl=f['gfs_clim']; scales=f['output_scale'];
    h=T.astype(int)%24; nt=t.astype(int)%24; tr=t<E0
    ref=Normalizer.fit(x[tr],y[tr],nt[tr]);
    for k in ('x_mean','x_sd','clim','anom_sd'): np.testing.assert_array_equal(getattr(n,k),getattr(ref,k))
    window,miss=temporal_windows(x,pd.to_datetime(t,utc=True)); inp=n.inputs(window[ids]); base=n.clim[h]+(bilinear(x[ids],s)-gfs_cl[h])
    nn=StarterCNN(s).eval(); state=torch.load(paths['checkpoint'],map_location='cpu',weights_only=True); nn.load_state_dict(state['weights'],strict=True)
    out=[]; feats=[]; hook=nn.dec[-1].register_forward_pre_hook(lambda module, args: feats.append(g.down(args[0].permute(0,2,3,1).numpy())))
    with torch.inference_mode():
        for i in range(0,len(ids),16):
            q=slice(i,i+16); out.append(nn(torch.from_numpy(inp[q]),torch.from_numpy(h[q]),torch.from_numpy(miss[ids][q])).numpy())
    hook.remove(); y0=base+np.concatenate(out)*scales
    with np.load(paths['prediction'],allow_pickle=False) as f:
        at=f['times']; sel=T<E1; ix=np.searchsorted(at,pd.to_datetime(T[sel]).strftime('%Y%m%d%H')); np.testing.assert_array_equal(at[ix],pd.to_datetime(T[sel]).strftime('%Y%m%d%H'))
        archived=f['prediction'][ix]; err=float(np.max(np.abs(y0[sel]-archived))); np.testing.assert_allclose(y0[sel],archived,atol=7e-5,rtol=2e-6)
    B=y0.astype(float); B[...,:2]=b28[...,:2]; yc=g.down(y[ids,...,2:]); bc=g.down(B[...,2:]); folds={}
    xx=np.concatenate(feats,axis=0); xx=np.concatenate((xx,np.ones_like(xx[..., :1])),-1)
    for name,tr,te in [('E0_internal',T<MID-PURGE,(T>=MID)&(T<E1-PURGE)),('E1',T<E1-PURGE,T>=E1)]:
        rows={'A1_e21':metrics(T[te],B[te],y[ids[te]],B[te],g)}
        for name1,w in [('A1_head_UV',0.),('A1_head_direction',2.)]:
            q=fit(xx[tr],(yc-bc)[tr]/UV,yc[tr],w); p=synthesis(B[te],bc[te]+(xx[te]@q)*UV,g)
            rows[name1]=metrics(T[te],B[te],y[ids[te]],p,g)
        folds[name]=dict(rows=rows,ntrain=int(tr.sum()),neval=int(te.sum())); print(name,[(k,round(v['score'],9)) for k,v in rows.items()],flush=True)
    write('a1',dict(checkpoint_key=key,archive_replay_max=err,folds=folds,seconds=perf_counter()-tick))


if __name__=='__main__': experiment()
