"""R10 low8 kernel: continuous OOF chord similarity, not an output correction."""
from time import perf_counter
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round35.diagnostics import add,metrics
from train.agent_a.round35.historical import enhance
from train.agent_a.round35.regional import fit_ridge,prepare
from train.agent_a.round35.run import load_panel,E0,E1,END
from .rotations import complexify,relative,unit,projector
from .run import write


def projected(x,a): return x.reshape(len(x),-1)@a/len(a)


def crossfit(t,x,targets,start,end):
    time=np.timedelta64(24,'h'); q=np.full(targets.shape,np.nan); cuts=[]
    starts=np.arange(np.datetime64('2024-03-17','h'),start,7*time)
    for a,b in [*(zip(starts,np.r_[starts[1:],start])),(start,end)]:
        test=(t>=a)&(t<b); tr=t<a-time
        if not test.any() or int(tr.sum())<96: continue
        model=fit_ridge(x[tr],targets[tr],.55); q[test]=model.predict(x[test]);
        cuts.append(dict(start=str(a),end=str(b),train=int(tr.sum()),test=int(test.sum()),last_train=str(t[tr][-1])))
    return q,cuts


def experiment():
    import pandas as pd
    from train.agent_a.round8.fit import aligned_base
    from train.agent_a.round8.protocol import read,sha
    from train.agent_a.round9.data import spacing,smooth
    from train.agent_a.round10.mkl import ROOT,geometry,Fold
    from train.agent_a.round10.local_kernels import region_variants
    from train.shared.preprocess import Normalizer

    tick=perf_counter(); t,x,y,s,ids,base=load_panel(True); gr=Grid(s,9); d=SimpleNamespace(x=x,y=y,times=pd.to_datetime(t,utc=True),static=s)
    repo=prepare(t,x,s,gr); raw=repo['tile_hodo']; fx=np.column_stack((raw.mean(1),raw[:,::3,28:36].reshape(len(t),-1)))
    xw=complexify(repo['wind']); del repo
    yy=complexify(gr.down(y[...,2:])); a=projector(gr.shape,16); q,f=relative(yy,xw); awake=np.abs(yy)>=.3
    chord=np.where(awake,unit(q),0j); speed=np.abs(yy); h=t.astype(int)%24
    pred_labels={k:projected(q0,a) for k,q0 in dict(relative_chord=chord,radial=speed,cartesian=yy).items()}
    y0=pd.to_datetime(t,utc=True); features,_=geometry(d); dist=spacing(s); out={}
    for name,beg,end in [('E0',E0,E1),('E1',E1,END)]:
        tr=np.flatnonzero(t<beg); va=np.flatnonzero((t>=beg)&(t<end)); keep=t[va].astype(int)%3==0
        fd=Fold(d,features,tr,va,dist); rec=read(ROOT/'mkl/early-s0.json')['mkl-eof-major']['files'][name]; w=rec['metadata']['weights']; gm,qm,actual=fd.policy('inner',(w[0]-1/6)*6/5)
        np.testing.assert_allclose(actual,w,atol=1e-14)
        n=Normalizer.fit(x[tr],y[tr],h[tr]); bt,_,_,_=aligned_base(d,tr,va,n,h,0); low=smooth((y[tr,...,2:]-bt[...,2:]).astype(float),dist,15).reshape(len(tr),-1); fd.y=low-low.mean(0)
        def calc(g,z): return (.25*(.4*region_variants(fd,g,z,d,8,True)['reg8-shared'])).astype('float32')
        orig=calc(gm,qm); m=read(ROOT/'local_kernels/early-uv.json')['low8']['files'][name]; art=m['artifact']; path=Path(art['path'])
        if sha(path)!=art['sha256'] or m['bounds']!=[str(beg)[:10],str(end)[:10]]: raise ValueError('R10 artifact provenance')
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['times'],y0[va].strftime('%Y%m%d%H')); np.testing.assert_array_equal(z['delta'],orig)
        tst=(t[ids]>=beg)&(t[ids]<end); np.testing.assert_array_equal(t[ids][tst],t[va][keep]); b=base[tst]; target=y[va][keep]; ts=t[va][keep]
        arms={}; meta={}; book={}
        for k,z in pred_labels.items():
            v=np.column_stack((z.real,z.imag)) if np.iscomplexobj(z) else np.column_stack((z,np.zeros_like(z)))
            pred,book[k]=crossfit(t,fx,v,beg,end); active=np.isfinite(pred).all(1); ref=active&(t<beg)
            if not np.all(active[va]): raise ValueError('Missing causal fold predictions')
            q=(pred-np.mean(pred[ref],axis=0))/np.maximum(np.std(pred[ref],axis=0),.03)
            q=np.where(active[:,None],np.clip(q,-3,3),0.)
            arms[k]=q; meta[k]=int(ref.sum())
        clock=np.column_stack((np.sin(h*np.pi/12),np.cos(h*np.pi/12))); mask=np.isfinite(pred).all(1); arms['clock']=clock*mask[:,None]
        rows={}
        for k,z in arms.items():
            delta=(calc(*enhance(gm,qm,z[tr],z[va]))-orig)[keep]; rows[k]=metrics(ts,b,target,add(b,delta),gr)
        out[name]=dict(rows=rows,original_parity=0.,oof_folds=book,crossfit_support=meta,archive_sha256=art['sha256'])
        print(name,'identical low8',[(k,round(v['delta'],9)) for k,v in rows.items()],flush=True)
    write('r10',dict(folds=out,seconds=perf_counter()-tick))
