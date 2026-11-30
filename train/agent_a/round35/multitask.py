"""Matched CPU multitask experiment: same parameters and updates, different loss."""
from time import perf_counter

import numpy as np
from scipy.special import expit
from train.agent_a.round16.operators import Grid

from .run import E0,E1,END,ROOT,load_panel,write,write_results
from .events import labels,reduce
from .regional import prepare,fit_ridge,climatology
from .diagnostics import metrics,synthesis,UV
from .circular import unit,speed


def features(repo):
    x=repo['tile_hodo']; w=repo['region_wind']; avg=x.mean(1,keepdims=True)
    return np.concatenate((x,np.broadcast_to(avg,x.shape),w-w.mean(1,keepdims=True)),-1)


def transformed(x,tr):
    q=x[tr].reshape(-1,x.shape[-1]); u=q.mean(0); s=np.maximum(q.std(0),1e-8)
    return np.clip((x-u)/s,-5,5).astype('float32')


def train(a,target,valid,train_idx,*,width,seed,aux,epochs=64):
    d=a.shape[-1]; rng=np.random.default_rng(seed); k=target.shape[-1]
    par=[(rng.normal(size=(d,width))*.55/np.sqrt(d)).astype('float32'),np.zeros(width,dtype='float32'),
         (rng.normal(size=(width,k))*.25/np.sqrt(width)).astype('float32'),np.zeros(k,dtype='float32')]
    m=[np.zeros_like(v) for v in par]; v=[np.zeros_like(v) for v in par]; step=0; curve=[]
    for ep in range(epochs):
        idx=rng.permutation(train_idx); losses=[]
        for q in np.array_split(idx,max(1,len(idx)//30)):
            A,B,C,D=par; x=a[q].reshape(-1,d); yy=target[q].reshape(-1,k); w=valid[q].reshape(-1,k)
            z=np.tanh(x@A+B); o=z@C+D; diff=o-yy; error=diff.copy(); error[:,2]=expit(o[:,2])-yy[:,2]; error[:,7]=expit(o[:,7])-yy[:,7]
            error*=w; error[:,2:]*=aux; error/=len(x)
            dz=(error@C.T)*(1-z*z); grad=[x.T@dz+.025*A,dz.sum(0),z.T@error+.025*C,error.sum(0)]
            step+=1; factor=.006*(.25+.75*(1+np.cos(ep*np.pi/epochs))*.5)
            for i,gg in enumerate(grad):
                m[i]=.9*m[i]+.1*gg; v[i]=.999*v[i]+.001*gg*gg
                par[i]-=factor*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-7)
            losses.append(np.mean(diff[:,:2]**2))
        if ep in (0,7,15,31,47,epochs-1): curve.append(dict(epoch=ep+1,mse_vector=float(np.mean(losses))))
    return par,curve,step


def infer(p,xx):
    A,B,C,D=p; return np.tanh(xx@A+B)@C+D


def make_targets(t,dy,reg,mask,tr):
    cl=climatology(t,dy,tr); bg=cl[t.astype(int)%24]; obs=reg['vector']; scalar=speed(obs)
    an=(obs-reduce(bg,mask))/UV
    z=np.concatenate((an,reg['event'][...,None],unit(obs),scalar[...,None]/3,
        np.nan_to_num(np.abs(reg['angle']),nan=0)[...,None]/180,(obs[...,1:]>=0)),axis=-1).astype('float32')
    w=np.ones(z.shape,dtype='float32'); w[...,2]=reg['good']; w[...,3:5]=(scalar>=.3)[...,None]; w[...,6]=reg['good'];
    return bg,z,w


def experiment():
    begin=perf_counter(); t,x,y,s,ids,b=load_panel(True); g=Grid(s,9); dy=g.down(y[...,2:]); repo=prepare(t,x,s,g); m=repo['mask']; reg=labels(t,dy,m); cell=labels(t,dy);
    f=features(repo); h=t.astype(int)%3==0; base_cut=t[ids]; out={}; rows={}
    folds=[('E0_internal',np.datetime64('2024-04-14','h'),E1),('E0',E0,E1),('E1',E1,END)]
    for name,start,end in folds:
        tr=(t<start-np.timedelta64(24,'h')) & h; te=(t>=start)&(t<end)&h
        th=t[te]; bg,z,w=make_targets(t,dy,reg,m,tr); design=transformed(f,tr); v=repo['hodo']; flat=lambda x:x.reshape(-1,x.shape[-1]);
        local=fit_ridge(flat(v[tr]),flat((dy-bg)[tr]),.12).predict(v[te]); sub=local-reduce(local,m)[:,m]
        mask=(base_cut>=start)&(base_cut<end); bb=b[mask]; yy=y[te]; np.testing.assert_array_equal(th,base_cut[mask]); rr={}; res={}; cell_test={k:v[te] for k,v in cell.items()};
        cl=bg[te]
        for width in (16,40):
            for mode,aux in [('uv',0.),('multi',.22)]:
                ens=[]; r={}
                for seed in (35,135,235):
                    p,curve,steps=train(design,z,w,np.flatnonzero(tr),width=width,seed=seed,aux=aux)
                    p_uv=infer(p,design[te])[...,:2]*UV; v0=cl+sub+p_uv[:,m]; ens.append(v0)
                    r[str(seed)]=dict(curve=curve,steps=steps,parameters=sum(v.size for v in p),score=metrics(th,bb,yy,synthesis(bb,v0,g),g,cell_test)['score'])
                key=f'{mode}{width}'; arr=np.mean(ens,0); rr[key]=metrics(th,bb,yy,synthesis(bb,arr,g),g,cell_test); res[key]=r
        out[name]=dict(ntrain=int(tr.sum()),test=int(te.sum()),seeds=res)
        rows[name+'/deep']=rr
        print(name,[(k,round(v['score'],9)) for k,v in rr.items()],flush=True)
    write('deep',dict(folds=out,scores=rows,seconds=perf_counter()-begin));
    import json
    for f0,key in [('models.json',''),('oracles.json','/oracle')]:
        if (ROOT/f0).is_file(): rows.update({name+key:q for name,q in json.loads((ROOT/f0).read_text())['scores'].items()})
    write_results(rows)
