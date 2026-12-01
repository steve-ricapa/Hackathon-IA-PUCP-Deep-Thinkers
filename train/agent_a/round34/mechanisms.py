"""Follow-up: episodic phase representability and parameter transfer (not selection)."""
import numpy as np

from .campaign import E0,E1,validation,fit,apply,basic_score,area_sse,contrasts,grids,physical
from .diagnostics import remap, UV, cross
from .phase import harmonic, cycle, exact_index
from .run import ROOT, panel, write
from .thermal import factorial


def turning_panel(t,x,s,ids,g,base,resid,train,test,early,late,y):
    """Contrast the observed failure on large turns without conditioning on observed WRF turns."""
    prev=exact_index(t,t[ids],3); ok=prev>=0
    now=remap(x[ids,...,2:],s); then=remap(x[np.where(ok,prev,ids),...,2:],s)
    now=g.parts(now)[0]; then=g.parts(then)[0]; bc=g.parts(base[...,2:].astype(float))[0]
    a,b=np.linalg.norm(now,axis=-1),np.linalg.norm(then,axis=-1)
    nc=(a>.3)&(b>.3)&ok[:,None,None]&(np.linalg.norm(bc,axis=-1)>.3)
    turn=np.arctan2(np.sum(cross(then)*now,-1),np.sum(then*now,-1)); turn=np.where(nc,np.clip(turn,-np.pi/2,np.pi/2),0.)
    # The same footprint and one parameter in each arm. Do not rotate R28's fine part.
    dirs={'turn_rotation':g.parts(cross(bc)*turn[...,None])[0],
          'turn_amplitude_control':g.parts(bc*turn[...,None])[0],
          'wind_tendency_control':(now-then)*ok[:,None,None,None]}
    result={}
    for k,p in dirs.items():
        e={}
        for stage,a,b in [('E0_internal',early,late),('E1',train,test)]:
            w=float(fit([p[a]],resid[a],.55)[0]); d=w*p[b]
            if k=='turn_rotation':
                ang=np.clip(w*turn[b],-.35,.35); v=bc[b];
                d=g.parts((np.cos(ang)[...,None]-1)*v+np.sin(ang)[...,None]*cross(v))[0]
            bs=basic_score(base[b],y[b])[0]; sc,rm=basic_score(apply(base[b],d),y[b]);
            rr=g.parts(resid[b])[0]
            e[stage]=dict(score=sc,delta=sc-bs,rmse=rm,coefficient=w,eval_n=int(b.sum()),
                          coarse9_recovered=float(1-area_sse(rr-g.parts(d)[0],g).sum()/area_sse(rr,g).sum()))
        result[k]=e
    return result


def audit():
    t,x,y,s,ids,b,_=panel(True); ok=t[ids].astype(int)%3==0; ids,b=ids[ok],b[ok]; y=y[ids].astype(float)
    tc=t[ids]; tr,te,early,late=validation(tc); r=y[...,2:]-b[...,2:]; gr=grids(s); g=gr[9]; gw=remap(x[ids],s)
    h=harmonic(tc[tr],b[tr,...,2:]); c=cycle(tc,h); rv=cycle(tc,h,derivative=True)
    scans=np.linspace(-3,3,49); phase=np.stack([cycle(tc,h,q)-c for q in scans]);
    # Pick shift by normalized SSE, not SCORE; only retain oracle summaries.
    z=(phase-r)/UV; loss=np.sum(z*z,(2,3,4))
    episodes={}; yp=np.zeros_like(r[te]); matched=np.zeros(len(tc),bool)
    for cut,subset in ((E0,~te),(E1,te)):
        wd=(tc.astype(int)-cut.astype(int))//72
        for k in np.unique(wd[subset]):
            m=(wd==k)&subset; a=int(np.argmin(loss[:,m].sum(1)))
            d=phase[a,m]; n=float(np.sum(((r[m]-d)/UV)**2)); den=float(np.sum((r[m]/UV)**2))
            episodes[str(tc[m][0])]=dict(hours=int(m.sum()),delay=float(scans[a]),fraction_sse=1-n/den)
            if cut==E1:
                yp[m[te]]=d; matched|=m
    np.testing.assert_array_equal(matched,te)
    cf,_=basic_score(apply(b[te],yp),y[te]); bs,_=basic_score(b[te],y[te]);
    physical_fields=physical(tc,gw,s); transfer={}
    for label,q in dict(phase=rv,amplitude=c,**physical_fields).items():
        rr=g.parts(r)[0]; d=g.parts(q)[0]
        vals={};
        for name,m in dict(E0_early=early,E0_late=late,E1=te).items():
            # Independent local fits for identifiability; never exported to inference.
            a=float(fit([d[m]],rr[m],0)[0]); ss=float(area_sse(rr[m],g).sum())
            vals[name]=dict(hours=int(m.sum()),local_oracle_scalar=a,oracular_coarse9_recovered=float(1-area_sse(rr[m]-a*d[m],g).sum()/ss))
    transfer[label]=vals
    pilot={}
    if (ROOT/'pilot.npz').is_file():
        with np.load(ROOT/'pilot.npz',allow_pickle=False) as f:
            t0=f['time']; j=np.searchsorted(tc,t0); np.testing.assert_array_equal(tc[j],t0); fs=f['uv']
            fields=dict(zip(('thermal','stability','interaction'),factorial(fs.swapaxes(0,1)))); fields['mechanical']=fs[:,0]-gw[j,...,2:]
            pilot=dict(hours=len(j),oracle_signals=contrasts(fields,r[j],gr),scores=dict(R28=basic_score(b[j],y[j])[0]))
            for i,name in enumerate(('M00','M10','M01','M11')):
                pilot['scores'][name]=basic_score(apply(b[j],fs[:,i]-b[j,...,2:]),y[j])[0]
    direct={}; phys_check={}
    if physical_fields:
        with np.load(ROOT/'full.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['time'],tc); panel_uv=f['uv']
        for name,fc in zip(('M00','M10','M01','M11'),panel_uv.swapaxes(0,1)):
            score,rm=basic_score(apply(b,fc-b[...,2:]),y); direct[name]=dict(score=score,rmse=rm)
        early_baseline=basic_score(b[late],y[late])[0]
        for name,d in physical_fields.items():
            for band,dc in [('all',d),('9',g.parts(d)[0]),('fine',g.parts(d)[1])]:
                w=float(fit([dc[early]],r[early],.15)[0]); sc,rm=basic_score(apply(b[late],w*dc[late]),y[late])
                phys_check[f'{name}/{band}']=dict(score=sc,delta=sc-early_baseline,coefficient=w,rmse=rm,hours=int(late.sum()))
    u=np.sum((r[te]/UV)**2); qu=float(np.sum(((r[te]-yp)/UV)**2));
    ans=dict(phase_72h_oracle=dict(episodes=episodes,e1_score=cf,e1_delta=cf-bs,e1_total_sse_recovered=1-qu/u,
                   e1_coarse9_recovered=float(1-area_sse(g.parts((r[te]-yp))[0],g).sum()/area_sse(g.parts(r[te])[0],g).sum())),
             block_parameter_oracles=transfer,paired_pilot=pilot,direct_full=direct,physical_internal_check=phys_check,
             causal_turning_check=turning_panel(t,x,s,ids,g,b,r,tr,te,early,late,y))
    write('mechanisms',ans); print(ans['phase_72h_oracle'],flush=True)
