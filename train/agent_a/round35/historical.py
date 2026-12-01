"""H20: gated similarity inside a regenerated, audited native R10 low8 term."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from .run import E0,E1,END,load_panel,write
from .classifiers import fit_logistic
from .diagnostics import metrics,add
from .events import labels
from .regional import prepare


def oof(t,x,lab,k,begin,end,valid):
    p=np.full((*lab.shape,k),1/k); splits=[]
    for a in np.arange(np.datetime64('2024-03-24','h'),end,np.timedelta64(7*24,'h')):
        te=(t>=a)&(t<min(end,a+np.timedelta64(7*24,'h')))&(t<begin)
        if not te.any(): continue
        tr=(t<a-np.timedelta64(24,'h'))[:,None]&valid
        if tr.sum()<100: continue
        p[te]=fit_logistic(x[tr],lab[tr],k).predict(x[te]); splits.append(dict(first=str(t[te][0]),last=str(t[te][-1]),train_hours=int(tr.any(1).sum())))
    a=(t>=begin)&(t<end); tr=(t<begin-np.timedelta64(24,'h'))[:,None]&valid
    p[a]=fit_logistic(x[tr],lab[tr],k).predict(x[a]); return p,splits


def enhance(g,z,u,v):
    # PSD similarity through a Schur product with a unit-diagonal Gaussian kernel.
    def k(a,b):
        return .8+.2*np.exp(-.5*np.mean((a[:,None]-b[None])**2,axis=-1))
    return g*k(u,u),z*k(u,v)


def legacy_experiment():
    from train.agent_a.round16.operators import Grid
    from train.agent_a.round9.data import spacing,smooth
    from train.agent_a.round10.mkl import geometry,Fold,ROOT
    from train.agent_a.round10.local_kernels import region_variants
    from train.agent_a.round8.fit import aligned_base
    from train.agent_a.round8.protocol import read,sha
    from train.shared.preprocess import Normalizer
    import pandas as pd
    from pathlib import Path

    tick=perf_counter(); t,x,y,s,ids,b=load_panel(True); gr=Grid(s,9); d=SimpleNamespace(x=x,y=y,times=pd.to_datetime(t,utc=True),static=s)
    repo=prepare(t,x,s,gr); obs=labels(t,gr.down(y[...,2:]),repo['mask']); gx=repo['tile_hodo']; del repo
    features,_=geometry(d); notes={}; dist=spacing(s)
    for name,beg,end in [('E0',E0,E1),('E1',E1,END)]:
        tr=np.flatnonzero(t<beg); va=np.flatnonzero((t>=beg)&(t<end)); sc=t[va].astype(int)%3==0
        f=Fold(d,features,tr,va,dist); row=read(ROOT/'mkl/early-s0.json')['mkl-eof-major']['files'][name]
        w=row['metadata']['weights']; gm,qm,actual=f.policy('inner',(w[0]-1/6)*6/5); np.testing.assert_allclose(actual,w,atol=1e-14)
        h=t.astype(int)%24; n=Normalizer.fit(x[tr],y[tr],h[tr]); bt,_,_,_=aligned_base(d,tr,va,n,h,0)
        low=smooth((y[tr,...,2:]-bt[...,2:]).astype('float64'),dist,15).reshape(len(tr),-1); f.y=low-low.mean(0)
        def calc(aa,bb): return (.25*(.4*region_variants(f,aa,bb,d,8,True)['reg8-shared'])).astype('float32')
        part=calc(gm,qm); location=read(ROOT/'local_kernels/early-uv.json')['low8']['files'][name]; art=location['artifact']; path=Path(art['path'])
        if sha(path)!=art['sha256'] or location['bounds']!=[str(beg)[:10],str(end)[:10]]: raise ValueError('R10 artifact provenance')
        with np.load(path,allow_pickle=False) as f1:
            np.testing.assert_array_equal(f1['times'],d.times[va].strftime('%Y%m%d%H')); old=f1['delta']
        diff=float(np.max(np.abs(part-old))); notes[name]=dict(parity_max_error=diff,recipe='R10 low8');
        if not np.allclose(part,old,atol=5e-6,rtol=2e-5):
            notes[name]['blocked']='Historical component does not reproduce'; continue
        pv,es=oof(t,gx,obs['event'].astype(int),2,beg,end,obs['good']); ps,ss=oof(t,gx,obs['sector4'],5,beg,end,np.ones(obs['sector4'].shape,bool));
        cyc=np.column_stack((np.sin(h*np.pi/12),np.cos(h*np.pi/12))); z={'clock':cyc,'event':pv[...,1],'sector':ps.reshape(len(t),-1)}
        bsub=b[(t[ids]>=beg)&(t[ids]<end)]; np.testing.assert_array_equal(t[va][sc],t[ids][(t[ids]>=beg)&(t[ids]<end)]);
        yy=y[va][sc]; ts=t[va][sc]; series={}
        for k,arr in z.items():
            pred=calc(*enhance(gm,qm,arr[tr],arr[va])); fields=add(bsub,(pred-part)[sc]); series[k]=metrics(ts,bsub,yy,fields,gr)
        notes[name].update(arms=series,train_hourly=len(tr),event_oof=es,sector_oof=ss)
        print(name,'native low8 parity',diff,[(k,round(v['delta'],9)) for k,v in series.items()],flush=True)
    write('r10',dict(folds=notes,seconds=perf_counter()-tick)); print(notes.keys(),flush=True)
