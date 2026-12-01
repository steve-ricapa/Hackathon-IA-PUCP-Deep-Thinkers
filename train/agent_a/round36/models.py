"""Early-only modal regressions of phase and joint complex wind moments."""
from time import perf_counter
import numpy as np
from train.agent_a.round16.operators import Grid
from train.agent_a.round33.run import provenance
from train.agent_a.round35.diagnostics import synthesis,metrics
from train.agent_a.round35.circular import CALM,polar_oracles
from train.agent_a.round35.regional import prepare,fit_ridge,climatology,Ridge
from train.agent_a.round35.integration import blend,blend_fit
from train.agent_a.round35.run import load_panel,E0,E1
from .rotations import complexify,vector,unit,relative,projector,Objective,moments
from .run import ROOT,write

PURGE=np.timedelta64(24,'h'); MID=np.datetime64('2024-04-14','h')


def components(t,x,s,idx,b,g):
    repo=prepare(t,x,s,g); down=complexify(g.down(b[...,2:].astype(float))); a=complexify(repo['wind'][idx]);
    local=repo['tile_hodo'][idx]; features=np.column_stack((local.mean(1),local[:,::3,28:36].reshape(len(idx),-1),
        np.column_stack((np.abs(down).mean((1,2)),down.real.mean((1,2)),down.imag.mean((1,2))))))
    clock=np.stack([np.cos(t[idx].astype(int)%24*i*np.pi/12) for i in (1,2)]+[np.sin(t[idx].astype(int)%24*i*np.pi/12) for i in (1,2)],1)
    current=np.column_stack((repo['tile_now'][idx].mean(1),repo['tile_now'][idx,::3,28:36].reshape(len(idx),-1),features[:,-3:]))
    return features,current,clock,down,a


def regress(t,x,target,tr, *, lam=.30):
    shape=target.shape[1:]; n=len(t); h=t.astype(int)%24; cl=climatology(t,target,tr)
    rows=(target[tr]-cl[h[tr]]).reshape(int(tr.sum()),-1)
    model=fit_ridge(x[tr],rows,lam); return model.predict(x).reshape(n,*shape)+cl[h],dict(mean=model.mean,sd=model.sd,w=model.w,cl=cl)


def fit_moment(t,x,z,tr,a):
    k=np.einsum('ti,ik->tk',z.reshape(len(z),-1),a)/len(a)
    p,state=regress(t,x,k,tr)
    return (p@a.T).reshape(z.shape),state


def clip_radial(z,limit):
    return unit(z)*np.minimum(limit,np.abs(z))


def model_panel(t,b,z,relative_g,yy,tr,te,x,cur,clock,g):
    n=len(t); preds={}; state={}; oracle_rows={}; targets={}; ref={};
    cb=z; cy=complexify(g.down(yy[...,2:]))
    # Read prefix labels only inside the policy fit; evaluation labels used below for scoring/oracle separately.
    for rank in (4,16,32):
        a=projector(g.shape,rank)
        opt=Objective(b[tr,...,2:],yy[tr,...,2:],g)
        coeff,diag=opt.solve(a,multi=False)
        target=np.zeros((n,rank)); target[tr]=coeff
        ang,m=regress(t,x,target,tr,lam=1.)
        rawang=(ang@a.T).reshape(cb.shape); r=cb*np.exp(1j*rawang)
        preds[f'phase{rank}']=r; targets[f'phase{rank}']=diag
        if rank==16:
            contrast,_=regress(t,clock,target,tr,lam=1.)
            preds['phase16_clock']=cb*np.exp(1j*(contrast@a.T).reshape(cb.shape))
            c,_=regress(t,cur,target,tr,lam=1.)
            preds['phase16_now']=cb*np.exp(1j*(c@a.T).reshape(cb.shape))
        for key,anch in [('abs',np.ones_like(cb)),('rel_GFS',relative_g),('rel_R28',cb)]:
            m,frame=relative(cy,anch)
            # Direct joint moment E[S exp(i phi)|X], not E[S] times E[exp(i phi)].
            est,q=fit_moment(t,x,m,tr,a); preds[f'{key}{rank}']=clip_radial(est*frame,30.)
            if key=='rel_R28' and rank==16:
                state={**q,'a':a}
                chord=np.where(np.abs(cy)>=CALM,unit(m),0.); ch,chs=fit_moment(t,x,chord,tr,a)
                state.update({'ch_'+k:v for k,v in chs.items()})
                conc,ph=moments(ch); cc,phase=moments(est)
                sm,_=fit_moment(t,x,np.abs(cy),tr,a)
                preds['R28_chord_unit16']=np.abs(cb)*ph*frame
                preds['R28_chord_unnormalized16']=np.abs(cb)*conc*ph*frame
                preds['R28_chord_radial16']=np.abs(cb)*conc*unit(cb)
                preds['R28_factored16']=np.maximum(sm,0)*conc*ph*frame
                preds['R28_radial16']=np.abs(est)*unit(cb)
                preds['R28_direction16']=np.abs(cb)*phase*frame
                avg=estimate_quality(ch[te],chord[te],np.abs(cy[te])); ref['relative_chord16']=avg
                ab,_=fit_moment(t,cur,m,tr,a); preds['rel_R28_now16']=clip_radial(ab*frame,30.)
                ch0,_=fit_moment(t,clock,m,tr,a); preds['rel_R28_clock16']=clip_radial(ch0*frame,30.)
    base=b[te]; y=yy[te]; tt=t[te]
    d,_=polar_oracles(vector(cb[te]),vector(cy[te]));
    preds['R28']=cb; result={}; fields={}
    for k,v in preds.items():
        p=synthesis(base,vector(v[te]),g); fields[k]=p; result[k]=metrics(tt,base,y,p,g)
    exact=metrics(tt,base,y,synthesis(base,d,g),g); result['ORACLE_cell_direction']=exact
    eval_opt=Objective(base[...,2:],y[...,2:],g); mat=projector(g.shape,16); coeff,diag=eval_opt.solve(mat)
    q=eval_opt.apply(mat,coeff); result['ORACLE_phase16']=metrics(tt,base,y,synthesis(base,q,g),g)
    for k,dd in result.items():
        dd['fraction_exact_delta']=dd['delta']/exact['delta']
        dd['fraction_exact_sse_gain']=(result['R28']['sse_uv_norm']-dd['sse_uv_norm'])/(result['R28']['sse_uv_norm']-exact['sse_uv_norm'])
    return result,fields,state,dict(train_oracle=targets,eval16_oracle=diag,quality=ref)


def estimate_quality(p,y,speed):
    m=np.minimum(np.abs(p),1); good=speed>=CALM
    ans=[]
    for a,b in zip((0,.25,.5,.75),(.25,.5,.75,1.001)):
        z=(m>=a)&(m<b)&good
        if z.any(): ans.append(dict(n=int(z.sum()),predicted_length=float(m[z].mean()),mean_cosine=float(np.mean(np.real(unit(p[z])*np.conj(y[z])))),mean_speed=float(speed[z].mean())))
    return ans


def experiment():
    tick=perf_counter(); t,x,y,s,ids,b=load_panel(True); g=Grid(s,9); T=t[ids]; yy=y[ids].astype(float); b=b.astype(float)
    x0,cur,clock,cb,ag=components(t,x,s,ids,b,g)
    train0=T<MID-PURGE; late0=(T>=MID)&(T<E1-PURGE); train1=T<E1-PURGE; te=T>=E1
    outputs={}; w={}; keep=('phase16','rel_R2816','rel_GFS16','abs16','R28_chord_unnormalized16',
                             'R28_chord_unit16','R28_chord_radial16','R28_radial16','R28_direction16')
    for name,tr,test in [('E0_internal',train0,late0),('E1',train1,te)]:
        r,p,state,report=model_panel(T,b,cb,ag,yy,tr,test,x0,cur,clock,g)
        for k in keep:
            if name=='E0_internal': w[k]=blend_fit(b[test],p[k],yy[test])
            else:
                v=blend(b[test],p[k],w[k]); a=metrics(T[test],b[test],yy[test],v,g); a['fraction_exact_delta']=a['delta']/r['ORACLE_cell_direction']['delta']; r[k+'_blend_OOF']=a
        if name=='E1':
            for k in ('R28_chord_unit16','R28_chord_radial16'):
                p1=blend(b[test],p[k],w['R28_chord_unnormalized16']); a=metrics(T[test],b[test],yy[test],p1,g)
                a['fraction_exact_delta']=a['delta']/r['ORACLE_cell_direction']['delta']; r[k+'_blend_matched']=a
        outputs[name]=dict(rows=r,train=int(tr.sum()),eval=int(test.sum()),last_train=str(T[tr][-1]),detail=report)
        if name=='E1':
            ROOT.mkdir(parents=True,exist_ok=True)
            ch='R28_chord_unnormalized16'
            save('frozen',dict(**state,t=T[test],static=provenance(s),train_end=T[tr][-1],weight=w['rel_R2816'],ch_weight=w[ch]))
            save('reference',dict(absolute=p['rel_R2816'],blend=blend(b[test],p['rel_R2816'],w['rel_R2816']),
                                  ch_absolute=p[ch],ch_blend=blend(b[test],p[ch],w[ch])))
        print(name,[(k,round(a['score'],9)) for k,a in sorted(r.items(),key=lambda q:-q[1]['score'])],flush=True)
    write('models',dict(folds=outputs,weights_from_E0_internal=w,seconds=perf_counter()-tick))


def save(name,data):
    p=ROOT/(name+'.tmp.npz'); np.savez_compressed(p,**data); p.replace(ROOT/(name+'.npz'))


def replay():
    t,x,_,s,ids,b=load_panel(False); g=Grid(s,9); T=t[ids]; m=T>=E1; tick=perf_counter()
    with np.load(ROOT/'frozen.npz',allow_pickle=False) as f: st=dict(f)
    if st['train_end']>=E1-PURGE or str(st['static'])!=provenance(s): raise ValueError('Bad provenance')
    np.testing.assert_array_equal(st['t'],T[m]); x0,_,_,cb,_=components(t,x,s,ids,b,g)
    q=Ridge(st['mean'],st['sd'],st['w']).predict(x0[m])+st['cl'][T[m].astype(int)%24]
    q=(q@st['a'].T).reshape(cb[m].shape); _,ref=relative(cb[m],cb[m]); out=synthesis(b[m],vector(clip_radial(q*ref,30.)),g)
    p=blend(b[m],out,float(st['weight'])); np.testing.assert_array_equal(p[...,:2],b[m,...,:2]);
    ch=Ridge(st['ch_mean'],st['ch_sd'],st['ch_w']).predict(x0[m])+st['ch_cl'][T[m].astype(int)%24]
    ch=(ch@st['a'].T).reshape(cb[m].shape); cn,ph=moments(ch); pv=synthesis(b[m],vector(np.abs(cb[m])*cn*ph*ref),g)
    pb=blend(b[m],pv,float(st['ch_weight'])); np.testing.assert_array_equal(pb[...,:2],b[m,...,:2]);
    with np.load(ROOT/'reference.npz',allow_pickle=False) as f:
        err=float(max(np.max(np.abs(f['absolute']-out)),np.max(np.abs(f['blend']-p))))
        cherr=float(max(np.max(np.abs(f['ch_absolute']-pv)),np.max(np.abs(f['ch_blend']-pb))))
    if max(err,cherr)>1e-10: raise ValueError(f'Replay mismatch {err} / {cherr}')
    a=dict(hours=len(p),max_error=err,chord_max_error=cherr,no_evaluation_Y=True,seconds=perf_counter()-tick); write('replay',a); print(a,flush=True)
