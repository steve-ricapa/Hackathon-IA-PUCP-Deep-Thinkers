"""Chronological conditional reconstruction with a dedicated no-label replay."""
import json
from time import perf_counter

import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round33.data import R28,S
from train.agent_a.round33.run import provenance
from .run import ROOT,E0,E1,END,write,write_results,load_panel
from .diagnostics import metrics,synthesis,UV
from .regional import prepare,direct_field,reload_world
from .events import labels
from .classifiers import binary_metrics,base_rates,fit_logistic
from .experts import evaluate_family,reload_sector4
from .integration import blend,blend_fit

PURGE=np.timedelta64(24,'h')


def detect(t,repo,obs,tr,ts):
    true=obs['event']; valid=obs['good']; rr={}; g={}
    p={'rate':base_rates(t,true,valid,tr,False)[ts], 'clock':base_rates(t,true,valid,tr,True)[ts]}
    if not np.any(ts): raise ValueError('Empty detector test')
    for n in ('now','history','hodo'):
        x=repo['tile_'+n]; ok=tr[:,None]&valid
        f=fit_logistic(x[ok],true[ok].astype(int),2); p[n]=f.predict(x[ts])[...,1]; g[n]=dict(iterations=f.iterations,grad_max=f.grad_max)
    z=(t[ts].astype(int)%24); b=valid[ts]; a=true[ts]
    for n,pv in p.items():
        rr[n]=dict(overall=binary_metrics(pv,a,b),hour={str(k):binary_metrics(pv,a,b&(z==k)[:,None]) for k in np.unique(z)},
                   afternoon=binary_metrics(pv,a,b&(z==21)[:,None]))
    return rr,g


def evaluate(t,x,y,s,ids,b):
    clock=perf_counter(); g=Grid(s,9); dy=g.down(y[...,2:].astype(float)); repo=prepare(t,x,s,g); H=t.astype(int)%3==0
    region=labels(t,dy,repo['mask']); cell=labels(t,dy); outputs={}; gates={}; state={}; references={}; for_blend={}; diagnostics={}
    for name,start,end in [('E0',E0,E1),('E1',E1,END)]:
        tr=t<start-PURGE; mask=(t>=start)&(t<end)&H; q=(t[ids]>=start)&(t[ids]<end);
        np.testing.assert_array_equal(t[ids][q],t[mask]); base=b[q]; yy=y[mask]; tt=t[mask]; ev={k:v[mask] for k,v in cell.items()}
        rr,op=detect(t,repo,region,tr,mask); gates[name]=dict(detector=rr,optimization=op,ntrain_hours=int(tr.sum()),ntrain_scored=int((H&tr).sum()),
            train_last=str(t[tr][-1]),valid_tile_hours=int(region['good'][mask].sum()),n_event=int(region['event'][mask].sum()))
        # Train vector experts on the scored cadence; event classifiers above use the hourly prefix.
        tr_score=tr&H
        preds,info,frozen=evaluate_family(t,repo['hodo'],dy,tr_score,mask,region,repo)
        # World controls fit complete fields on an identical prefix and synthesize fine R28 unchanged.
        vw,rstate=direct_field(t,repo['world'],dy,tr_score,g,export=True); preds['ridge_world']=vw[mask]
        preds['rrr8_world']=direct_field(t,repo['world'],dy,tr_score,g,rank=8)[mask]
        v={};
        # Oracle vectors may be scored but are never passed to OOF fitting or stored in the model bundle.
        for k,a in preds.items():
            if not np.isfinite(a).all(): raise ValueError(f'Nonfinite {k}')
            v[k]=metrics(tt,base,yy,synthesis(base,a,g),g,ev)
        v['R28']=metrics(tt,base,yy,base,g,ev); gates[name]['families']=info
        candidates=('local_global','event_soft','event_sense_soft','rotation_soft','sector4_soft','sector8_soft',
            'sector4_speed_soft','speedbin_soft','event_sense_sector_soft','sector4_transition','ridge_world','rrr8_world',
            'v_sign_specialist','v_sign_joint_uv','afternoon_shared')
        if name=='E0':
            for k in candidates: for_blend[k]=blend_fit(base,synthesis(base,preds[k],g),yy)
        else:
            for k in candidates:
                a=synthesis(base,preds[k],g); p=blend(base,a,for_blend[k]); v[k+'_blend_E0']=metrics(tt,base,yy,p,g,ev)
            state=dict(**frozen,**rstate,weight=for_blend['sector4_soft'],world_weight=for_blend['ridge_world'],time=tt,
                       last_train=t[tr_score][-1],static_hash=provenance(s))
            sp=synthesis(base,preds['sector4_soft'],g); rw=synthesis(base,preds['ridge_world'],g)
            references=dict(time=tt,absolute=sp,blend=blend(base,sp,for_blend['sector4_soft']),
                            world_absolute=rw,world_blend=blend(base,rw,for_blend['ridge_world']))
        # Sequential information oracles (separate models, not nested optimal risks).
        diagnostics[name]={n:dict(score=v[n]['score'],gain_vs_global=v[n]['score']-v['local_global']['score'],
                            event_sse=v[n]['event']['sse'],out_sse=v[n]['other_valid']['sse']) for n in (
            'local_global','event_oracle','event_sense_oracle','event_sense_sector_oracle','sector4_oracle',
            'sector8_oracle','sector4_speed_oracle','speedbin_oracle','v_sign_oracle')}
        outputs[name]=v; print(name,[(k,round(a['score'],9)) for k,a in sorted(v.items(),key=lambda z:(z[1]['score']),reverse=True) if not k.endswith('_oracle')][:12],flush=True)
    a,b0=(outputs[k] for k in ('E0','E1')); pooled={}
    for key in a:
        x0,x1=a[key],b0[key]; w0,w1=x0['hours'],x1['hours']; nn=w0+w1
        # Recover pooled SSE from channelwise RMSE on equal pixel counts; never average scores.
        rm=np.sqrt((w0*np.square(x0['rmse'])+w1*np.square(x1['rmse']))/nn)
        coarse=sum(u['coarse_fine_sse9'][0] for u in (x0,x1)); cref=sum(u['coarse_fine_baseline'][0] for u in (x0,x1))
        pooled[key]=dict(hours=nn,score=float(1-np.mean(rm/S)),rmse=rm.tolist(),coarse9_recovered=1-coarse/cref)
    report=dict(scores=outputs,pooled_absolute=pooled,probs=gates,info_ladder=diagnostics,oof_weights=for_blend,seconds=perf_counter()-clock)
    return report,state,references


def models():
    t,x,y,s,j,b=load_panel(True); q,st,ref=evaluate(t,x,y,s,j,b)
    write('models',q); ROOT.mkdir(parents=True,exist_ok=True)
    for n,a in [('frozen-regime',st),('reference-regime',ref)]:
        p=ROOT/(n+'.tmp.npz'); np.savez_compressed(p,**a); p.replace(ROOT/(n+'.npz'))
    table=q['scores'].copy()
    if (ROOT/'oracles.json').is_file(): table.update({k+'/oracle':v for k,v in json.loads((ROOT/'oracles.json').read_text())['scores'].items()})
    write_results(table)
    print('seconds',q['seconds'],'weights',q['oof_weights'],flush=True)


def predict():
    t,x,_,s,ids,b=load_panel(False); g=Grid(s,9); tick=perf_counter()
    with np.load(ROOT/'frozen-regime.npz',allow_pickle=False) as f: st=dict(f)
    if st['last_train']>=E1-PURGE or str(st['static_hash'])!=provenance(s): raise ValueError('Provenance mismatch')
    ie=ids[t[ids]>=E1]; np.testing.assert_array_equal(t[ie],st['time']); bb=b[t[ids]>=E1]
    repo=prepare(t,x,s,g)
    reduced={'hodo':repo['hodo'][ie],'tile_hodo':repo['tile_hodo'][ie],'mask':repo['mask']}
    cc=reload_sector4(t[ie],reduced,st); p=synthesis(bb,cc,g); q=blend(bb,p,float(st['weight']))
    world=synthesis(bb,reload_world(t[ie],repo['world'][ie],g,st),g); w=blend(bb,world,float(st['world_weight']))
    with np.load(ROOT/'reference-regime.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['time'],t[ie]); diff=float(max(np.max(np.abs(p-f['absolute'])),np.max(np.abs(q-f['blend']))))
        wd=float(max(np.max(np.abs(world-f['world_absolute'])),np.max(np.abs(w-f['world_blend']))))
    if max(diff,wd)>1e-10: raise ValueError(f'Replay failed: {diff}, {wd}')
    for out in (q,w): np.testing.assert_array_equal(out[...,:2],bb[...,:2])
    out=dict(hours=len(q),max_error=diff,world_max_error=wd,wall_seconds=perf_counter()-tick,replay_with_y=False)
    write('replay',out); print(out,flush=True)


def audit_history():
    t,x,y,s,j,b=load_panel(True); g=Grid(s,9); out={}
    # load_panel has already validated both E0/E1 SHA-256 and timestamps.
    for name,a,b0 in [('E0',E0,E1),('E1',E1,END)]:
        use=j[(t[j]>=a)&(t[j]<b0)]; tt=t[use]; yy=y[use]; d={}
        with np.load(R28/'base'/f'{name}.npz',allow_pickle=False) as f:
            idx=np.searchsorted(f['time'],tt.astype('datetime64[ns]').astype('int64')); np.testing.assert_array_equal(f['time'][idx],tt.astype('datetime64[ns]').astype('int64'))
            for one,two in [('r7','r8'),('r9','r10')]:
                base=f[one][idx]; p=f[two][idx]; raw=metrics(tt,base,yy,p,g); same=base.copy(); same[...,2:]=p[...,2:]; wind=metrics(tt,base,yy,same,g)
                d[two]=dict(delta_four=raw['delta'],delta_fixed_RHT=wind['delta'],week=wind['week'])
        out[name]=d
    write('history',out); print(out,flush=True)


def deepen():
    from .multitask import experiment
    experiment()
