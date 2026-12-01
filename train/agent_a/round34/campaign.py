"""E0 purged OOF -> E1; oracle projections never feed the prediction bundle."""
import csv
from time import perf_counter

import numpy as np

from train.agent_a.round33.data import R28, S
from train.agent_a.round33.run import provenance
from train.agent_a.round33.geo import official_mesh
from train.agent_a.round33.windninja_cli import EXE_SHA
from .diagnostics import UV, remap, grids, area_sse, amplitude_direction, terrain
from .hybrid import fit, combine, apply
from .phase import harmonic, cycle, tendencies, exact_index, phase_stats
from .regional_flow import geometry, forcing, ridge_fit, ridge_predict, project
from .run import ROOT, panel, write
from .solar_geometry import solar, intervals
from .thermal import factorial, hash_array
from .stability import NAMES

E0=np.datetime64('2024-04-07','h'); E1=np.datetime64('2024-04-21','h'); PURGE=E1-np.timedelta64(24,'h')
MID=np.datetime64('2024-04-14','h'); EARLY=MID-np.timedelta64(24,'h')


def bands(z,g):
    return {str(k):[area_sse(p,gr).tolist() for p in gr.parts(z)] for k,gr in g.items()}


def validation(t):
    return (t>=E0)&(t<PURGE),t>=E1,t<EARLY,(t>=MID)&(t<PURGE)


def phase_inputs(t,all_t,gw,ii,s,train):
    lo,la=np.meshgrid(s['wrf_lons'],s['wrf_lats']); sv,h,el,_=solar(t,la,lo); groups=intervals(h,el)
    _,center_hour,_,_=solar(t,float(la.mean()),float(lo.mean()))
    hclock=center_hour*np.pi/12
    means=gw.mean((1,2)); diff,ok=tendencies(all_t,means[:,1],3)
    data=np.column_stack((means[ii],np.linalg.norm(means[ii,2:],axis=-1),diff[ii],ok[ii],sv[...,2].mean((1,2))))
    data=np.clip((data-data[train].mean(0))/np.maximum(data[train].std(0),1e-6),-3,3)
    clock=np.column_stack((np.sin(hclock),np.cos(hclock)))
    return np.column_stack((np.ones(len(t)),clock)),np.column_stack((np.ones(len(t)),clock,data)),groups


def phase_recipe(t,k,z,r,tr,te):
    c=cycle(t,k); dv=cycle(t,k,derivative=True)
    # Exact ramp of a fitted harmonic (never temporal shifts of actual forecasts).
    delta=np.clip(fit([dv[tr]],r[tr])[0],-3,3)
    amplitude=np.clip(fit([c[tr]],r[tr])[0],-.5,.5)
    result={'phase':cycle(t,k,delta)-c,'phase_linear':delta*dv,'amplitude':amplitude*c}
    w=fit([c[tr],dv[tr]],r[tr]); w=np.clip(w,[-.5,-3],[.5,3])
    result['phase+amp']=(1+w[0])*cycle(t,k,w[1])-c
    fitted={'phase_hours':float(delta),'amp':float(amplitude),'joint':w.tolist()}
    for name,x in z.items():
        a=fit([(dv*f[:,None,None,None])[tr] for f in x.T],r[tr],.65)
        result[name]=cycle(t,k,np.clip(x@a,-3,3))-c; fitted[name]=a.tolist()
    byhour=(t.astype(int)%24)//3
    # One shift per UTC 3 h bin, shrink to global through 8 effective hours.
    tmp=[]
    for h in range(8):
        sel=tr&(byhour==h); d=dv[sel]/UV; y=r[sel]/UV; q=float(np.sum(d*d)); p=float(np.sum(d*y))
        lam=q*8/max(1,int(sel.sum())); tmp.append(float(np.clip((p+lam*delta)/max(q+lam,1e-9),-3,3)))
    result['phase_hour']=cycle(t,k,np.array(tmp)[byhour])-c; fitted['hour']=tmp
    fitted['support']=int(te.sum())
    return result,c,dv,fitted


def basic_score(p,y):
    rm=np.sqrt(np.mean((p-y)**2,axis=(0,1,2))); return float(1-np.mean(rm/S)),rm.tolist()


def summary(t, p, b, y, gr, groups, speed, region):
    score,rm=basic_score(p,y); base,_=basic_score(b,y); r=y[...,2:]-p[...,2:]; rb=y[...,2:]-b[...,2:]
    _,_,m,a,x,_=amplitude_direction(p[...,2:],y[...,2:]); _,_,mb,ab,_,_=amplitude_direction(b[...,2:],y[...,2:]); mg=m&mb
    se=((p-y)**2).sum((1,2)); bse=((b-y)**2).sum((1,2))
    def ms(q): return float(1-np.mean(np.sqrt(q.sum(0)/(len(q)*p.shape[1]*p.shape[2]))/S))
    def time_group(width):
        v=(t.astype(int)-E1.astype(int))//width
        return {str(t[v==i][0]):dict(n=int((v==i).sum()),delta=ms(se[v==i])-ms(bse[v==i]),
                   without=ms(se[v!=i])-ms(bse[v!=i]) if np.any(v!=i) else None) for i in np.unique(v)}
    u=(r/UV)**2; ub=(rb/UV)**2; bb=bands(r,gr); bt=bands(rb,gr)
    def subset(m):
        m=np.broadcast_to(m,u.shape[:-1]); bo=float(ub[m].sum()); ne=float(u[m].sum())
        return dict(n=int(m.sum()),base_sse=bo,sse=ne,recovered=1-ne/bo if bo else None)
    return dict(hours=len(t),score=score,delta=score-base,rmse=rm,uv_normalized_sse=float(u.sum()),
                speed_rmse=float(np.sqrt(x.mean())),angle_mae=float(a[mg].mean()) if mg.any() else None,
                base_angle_mae=float(ab[mg].mean()) if mg.any() else None,angle_n=int(mg.sum()),
                bands=bb,coarse_recovered={k:float(1-np.sum(bb[k][0])/np.sum(bt[k][0])) for k in bb},
                fine_recovered={k:float(1-np.sum(bb[k][1])/np.sum(bt[k][1])) for k in bb},
                margin_fraction=(score-base)/(.60-base),remaining_to_060=.60-score,
                week=time_group(168),episode72=time_group(72),episode24=time_group(24),
                solar={k:subset(v) for k,v in groups.items()},speed={k:subset(v[:,None,None]) for k,v in speed.items()},
                regions={k:subset(v) for k,v in region.items()})


def contrasts(d, r, g):
    result={}
    for name,a in d.items():
        def sig(z,e):
            aa=(z/UV).reshape(-1,2); rr=(e/UV).reshape(-1,2); w=np.sum(aa*rr,0); qq=np.sum(aa**2,0)
            corr=[float(np.corrcoef(aa[:,i],rr[:,i])[0,1]) if np.std(aa[:,i])>1e-9 else None for i in range(2)]
            return dict(rms=np.sqrt(np.mean(z**2,axis=(0,1,2))).tolist(),correlation=corr,
                covariance=np.mean((aa-aa.mean(0))*(rr-rr.mean(0)),0).tolist(),dot=w.tolist(),
                oracle_diag_fraction=float(np.sum(w*w/np.maximum(qq,1e-20))/np.sum(rr**2)))
        result[name]=dict(full=sig(a,r),coarse9=sig(g[9].parts(a)[0],g[9].parts(r)[0]),fine9=sig(g[9].parts(a)[1],g[9].parts(r)[1]))
    return result


def physical(t,gw,s):
    name='full'; path=ROOT/f'{name}.npz'
    if not path.exists(): return {}
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['time'],t)
        if str(f['source'])!=provenance(s) or str(f['exe'])!=EXE_SHA or str(f['dem'])!=hash_array(official_mesh(s)[1]): raise ValueError('Unexpected factorial provenance')
        bank=f['uv']; assert bank.shape==(len(t),4,70,35,2) and np.isfinite(bank).all()
    z=dict(zip(('thermal','stability','interaction'),factorial(bank.swapaxes(0,1))))
    z['mechanical']=bank[:,0]-gw[...,2:]
    return z


def bank_fields(tc,s):
    p=ROOT/'bank.npz'
    if not p.is_file(): return {}
    with np.load(p,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['time'],tc)
        if tuple(f['names'])!=NAMES or str(f['source'])!=provenance(s) or str(f['dem'])!=hash_array(official_mesh(s)[1]) or str(f['exe'])!=EXE_SHA:
            raise ValueError('Unverified scenario bank')
        d=f['delta']
    if d.shape!=(len(tc),4,70,35,2) or not np.isfinite(d).all(): raise ValueError('Invalid scenario fields')
    return dict(zip(NAMES,d.swapaxes(0,1)))


def features(t,x,s,ids,b):
    g=grids(s); gw=remap(x,s); tc=t[ids]; tr,te,early,late=validation(tc)
    clock,weather,groups=phase_inputs(tc,t,gw,ids,s,tr)
    mode,generic,pack=geometry(s,g[9]); vars1,contrast=forcing(t,gw,pack)
    flags={k:z[ids] for k,z in vars1.items()}
    k=harmonic(tc[tr],b[tr,...,2:]); vs=np.linalg.norm(gw[...,2:].mean((1,2)),axis=-1)[ids]
    q=np.quantile(vs[tr],[1/3,2/3]); speed={k:z for k,z in zip(('low','middle','high'),(vs<q[0],(q[0]<=vs)&(vs<q[1]),vs>=q[1]))}
    return g,gw,tc,tr,te,early,late,clock,weather,groups,mode,generic,flags,k,speed,pack[-1],contrast[ids]


def export(path, out):
    temp=path.with_suffix('.tmp.npz'); np.savez_compressed(temp,**out); temp.replace(path)


def evaluate():
    tick=perf_counter(); t,x,y,s,j,b,_=panel(True); keep=t[j].astype(int)%3==0; ids=j[keep]; b=b[keep]; y=y[ids].astype(float)
    g,gw,tc,tr,te,early,late,clock,weather,groups,modes,generic,flags,k,speed,reg,contr=features(t,x,s,ids,b)
    r=y[...,2:]-b[...,2:]; br=b[...,2:].astype(float); n=tc[te]
    dc,c,dv,pc=phase_recipe(tc,k,dict(phase_solar=clock,phase_weather=weather),r,tr,te)
    results={}; coefficients={}; zero=np.zeros_like(r[te]); np.testing.assert_array_equal(apply(b[te],zero),b[te])
    def log(name,z,base=b[te],truth=y[te],times=n,m=te):
        p=apply(base,z)
        a=summary(times,p,base,truth,g,{k:v[m] for k,v in groups.items()},{k:v[m] for k,v in speed.items()},reg)
        results[name]=a; return p
    log('R28',zero)
    # Scalar estimates over whole/low/high bands. Fit only in physically tested band.
    def add(name,a,mask=tr,shrink=.15):
        q=fit(a[:,mask],r[mask],shrink); coefficients[name]=q.tolist()
        return log(name,combine(a[:,te],q))
    for name,d in dc.items(): log(name,d[te])
    # Internal check: frozen recipe early E0 -> later E0, with a 24 h gap.
    early_h=harmonic(tc[early],br[early]); i_clock,i_weather,_=phase_inputs(tc,t,gw,ids,s,early)
    early_c,_,_,_=phase_recipe(tc,early_h,dict(phase_solar=i_clock,phase_weather=i_weather),r,early,late)
    early_checks={k:dict(score=basic_score(apply(b[late],v[late]),y[late])[0]) for k,v in early_c.items()}
    early_base=basic_score(b[late],y[late])[0]
    for a in early_checks.values(): a['delta']=a['score']-early_base
    phase_a=g[9].parts(dv)[0]; add('phase_9km_linear',np.array([phase_a]))
    add('phase_fine_linear',np.array([g[9].parts(dv)[1]]))
    hour_clim=np.stack([r[tr&(tc.astype(int)%24==i)].mean(0) for i in range(0,24,3)])
    log('hour_climatology',.5*hour_clim[(tc[te].astype(int)%24)//3])
    comparisons={}; kY=harmonic(tc[tr],y[tr,...,2:]); kG=harmonic(tc[tr],gw[ids[tr],...,2:]); kV=harmonic(tc[te],y[te,...,2:]); kB=harmonic(tc[te],br[te]);
    for name,proj in {'all':lambda v:v,'9':lambda v:g[9].parts(v)[0],'15':lambda v:g[15].parts(v)[0],
                      '27':lambda v:g[27].parts(v)[0],'fine':lambda v:g[9].parts(v)[1]}.items():
        comparisons[name]=dict(gfs_vs_wrf_E0=phase_stats(proj(kG),proj(kY)), baseline_vs_wrf_E0=phase_stats(proj(k),proj(kY)),
                               baseline_vs_wrf_E1_descriptive=phase_stats(proj(kB),proj(kV)))
    _,_,v=np.linalg.svd((g[9].parts(r[tr])[0]/UV).reshape(int(tr.sum()),-1),full_matrices=False)
    eof=v[:len(modes)].reshape(modes.shape)
    rows={}
    for name,flag,spat in [('regional','now',modes),('regional_clock','clock',modes),('regional_geometry','geometry',modes),
                           ('regional_state','state',modes),('regional_lag4','lag4',modes),('regional_hysteresis','hysteresis',modes),
                           ('regional_EOF','now',eof),('regional_generic','now',generic)]:
        stat=ridge_fit(flags[flag][tr],r[tr],spat); z=ridge_predict(flags[flag],spat,stat)
        rows[name]=z; log(name,z[te]);
    # Predict late E0 and E1 with the same early fit; late E0 never trains its decoder.
    reg_oof=ridge_fit(flags['now'][early],r[early],modes); dz=ridge_predict(flags['now'],modes,reg_oof)
    # Phase is a label-free basis of previously emitted R28 values in this hybrid.
    kj=harmonic(tc[early],br[early]); derivative=cycle(tc,kj,derivative=True); pj=g[9].parts(derivative)[0]
    qphys=physical(tc,gw[ids],s)
    fcols=[qphys[key] for key in ('thermal','stability','interaction') if key in qphys]
    for name,p in qphys.items():
        add(name,np.array([p]));
        for scale in (9,15,27): add(f'{name}_{scale}km',np.array([g[scale].parts(p)[0]]))
        add(f'{name}_fine',np.array([g[9].parts(p)[1]]))
        if name in ('thermal','stability'):
            a1=np.zeros_like(p); a2=np.zeros_like(p); a1[...,0]=p[...,0]; a2[...,1]=p[...,1]
            add(f'{name}_diag',np.array([a1,a2]))
            add(f'{name}_rotation',np.array([p,np.stack((-p[...,1],p[...,0]),-1)]),shrink=.45)
    if fcols:
        add('physics_joint',np.array(fcols))
        add('physics_9km_joint',np.stack([g[9].parts(v)[0] for v in fcols]))
    bank=bank_fields(tc,s)
    if bank and fcols:
        for key,p in bank.items():
            add(key,np.array([p])); add(key+'_9km',np.array([g[9].parts(p)[0]]))
        alt=np.stack([g[9].parts(q)[0] for q in bank.values()]); a0=g[9].parts(qphys['thermal'])[0]; a1=g[9].parts(qphys['stability'])[0]
        # The same low-dimensional causal state in the bank and the fixed-scenario control.
        heat=contr[:,1:3]  # east-west / north-south GFS T contrasts, not pressure
        heat=np.clip((heat-heat[tr].mean(0))/np.maximum(heat[tr].std(0),1e-6),-3,3)
        cond=np.column_stack((np.ones(len(tc)),weather[:,3:5],weather[:,7:9],weather[:,-1],heat))
        def gated(columns): return np.stack([p*f[:,None,None,None] for p in columns for f in cond.T])
        add('scenario_bank_9km',alt,shrink=.45)
        add('scenario_thermal_control_9km',gated([a0]),shrink=1.)
        add('scenario_stability_control_9km',gated([a1]),shrink=1.)
        add('scenario_cloud_global_9km',alt[:2],shrink=.45)
        add('scenario_alpha_global_9km',alt[2:],shrink=.45)
        add('scenario_cloud_weather_9km',gated(alt[:2]),shrink=1.)
        add('scenario_alpha_weather_9km',gated(alt[2:]),shrink=1.)
    h0=np.stack([pj,dz]); h1=np.stack([pj,dz]+[g[9].parts(v)[0] for v in fcols]);
    add('hybrid_no_physics',h0,late); final=add('hybrid',h1,late)
    add('hybrid_amplitude_9km',np.concatenate((h1,g[9].parts(cycle(tc,kj))[0][None])),late)
    if fcols: add('hybrid_no_regional',h1[[0,2,3,4]],late)
    merged=dict(mechanical=[qphys['mechanical']] if qphys else [],thermal=fcols[:1],stability=fcols[1:2],
                interaction=fcols[2:3],phase=[dv],amplitude=[c],regional=[rows['regional']],phase_and_amplitude=[dv,c],
                combined=fcols+[dv,c,rows['regional']])
    if bank:
        merged['cloud_bank']=[bank[key] for key in NAMES[:2]]; merged['alpha_bank']=[bank[key] for key in NAMES[2:]]
    oracles={}
    for name,a in merged.items():
        if not a: continue
        q0=np.asarray(a)
        for band in ('all','9','fine'):
            q=q0[:,te] if band=='all' else np.stack([g[9].parts(z[te])[0 if band=='9' else 1] for z in q0]);
            qref=r[te] if band=='all' else g[9].parts(r[te])[0 if band=='9' else 1]
            ww=fit(q,qref,0); pred=combine(q,ww); dd=(qref-pred)/UV
            scor,_=basic_score(apply(b[te],pred),y[te]);
            oracles[f'{name}/{band}']=dict(coefficients=ww.tolist(),score=scor,delta=scor-results['R28']['score'],
                     band_sse_recovered=float(1-np.sum(dd**2)/np.sum((qref/UV)**2)),
                     area_band_sse_recovered=float(1-area_sse(qref-pred,g[9]).sum()/area_sse(qref,g[9]).sum()))
    # Bounded exact phase oracle and per-time modal representability are distinct diagnostics.
    ds=np.linspace(-3,3,25); os=[basic_score(apply(b[te],cycle(n,k,d)-c[te]),y[te])[0] for d in ds]
    oi=int(np.argmax(os)); oracles['phase_bounded_exact']=dict(delta=float(os[oi]-results['R28']['score']),shift=float(ds[oi]),score=os[oi])
    for name,z in [('terrain',modes),('EOF',eof),('generic',generic)]:
        pr=project(r[te],z); a=summary(n,apply(b[te],pr),b[te],y[te],g,{k:v[te] for k,v in groups.items()},
                       {k:v[te] for k,v in speed.items()},reg)
        oracles[f'regional_modes_{name}']=dict(score=a['score'],delta=a['delta'],coarse_recovered=a['coarse_recovered'])
    # Paired early-proxy question (frozen adjacent increments, not R8/R10 refits).
    stair=proxy_audit(t,ids,y)
    # Separate R34 experimental hybrid artifact; not an export of R28's input pipeline.
    state=dict(kj=kj,mode=modes,mu=reg_oof[0],sigma=reg_oof[1],beta=reg_oof[2],coeff=coefficients['hybrid'],physical=bool(fcols),
               amplitude_k=k,amplitude_scalar=pc['amp'],
               time=n,source=provenance(s),last_fit_time=tc[late][-1],eval_start=str(E1))
    export(ROOT/'frozen.npz',state); export(ROOT/'hybrid-reference.npz',dict(time=n,pred=final,amplitude=apply(b[te],dc['amplitude'][te])))
    timing=perf_counter()-tick
    output=dict(results=results,oracle=oracles,coefficients=coefficients,phase_fit=pc,harmonic=comparisons,early_phase_check=early_checks,
        signals=contrasts({**{k:z[te] for k,z in qphys.items()},'phase_derivative':dv[te],'regional':rows['regional'][te]},r[te],g),
        hours=dict(train=int(tr.sum()),early=int(early.sum()),late=int(late.sum()),evaluation=int(te.sum())),
        proxies=stair,regional_contrast=dict(names=['valley-crest','east-west','north-south','high-low'],
            e0_mean=contr[tr].mean(0).tolist(),e1_mean=contr[te].mean(0).tolist(),e0_std=contr[tr].std(0).tolist(),e1_std=contr[te].std(0).tolist()),seconds=timing)
    write('evaluation',output)
    with (ROOT/'RESULTS.csv').open('w',newline='',encoding='utf-8') as o:
        cols=['name','hours','score','delta','rmse_rh','rmse_t','rmse_u','rmse_v','rmse_speed','angle_mae','sse9_recovered','fine9_recovered','margin_fraction']
        w=csv.writer(o); w.writerow(cols)
        for name,a in results.items(): w.writerow([name,a['hours'],a['score'],a['delta'],*a['rmse'],a['speed_rmse'],a['angle_mae'],a['coarse_recovered']['9'],a['fine_recovered']['9'],a['margin_fraction']])
    print(sorted([(k,round(a['score'],9),round(a['delta'],9)) for k,a in results.items()],key=lambda q:q[1],reverse=True)[:16],flush=True)
    print('seconds',timing,flush=True)


def proxy_audit(t,ids,y):
    out={}
    for k,m in enumerate((t[ids]<E1,t[ids]>=E1)):
        with np.load(R28/'base'/f'E{k}.npz',allow_pickle=False) as f:
            js=np.searchsorted(f['time'],t[ids[m]].astype('datetime64[ns]').astype('int64'))
            np.testing.assert_array_equal(f['time'][js],t[ids[m]].astype('datetime64[ns]').astype('int64'))
            u={}
            for a,b in [('r7','r8'),('r9','r10')]:
                p=f[a][js]; z=f[b][js]; s0=basic_score(p,y[m])[0]; s1=basic_score(z,y[m])[0]
                u[b]=dict(before=s0,after=s1,delta=s1-s0,crosses_005=(s1-s0)>=.005)
            out[f'E{k}']=u
    return out


def predict():
    tick=perf_counter(); t,x,_,s,j,b,_=panel(False)
    keep=t[j].astype(int)%3==0; ids=j[keep]; b=b[keep]; tc=t[ids]; te=tc>=E1
    with np.load(ROOT/'frozen.npz',allow_pickle=False) as f: state=dict(f)
    if str(state['source'])!=provenance(s) or state['last_fit_time']>=E1: raise ValueError('Bad fit provenance')
    np.testing.assert_array_equal(tc[te],state['time'])
    g=grids(s); gw=remap(x[:ids[-1]+1],s); _,_,pack=geometry(s,g[9]); data,_=forcing(t[:len(gw)],gw,pack)
    reg=ridge_predict(data['now'][ids[te]],state['mode'],(state['mu'],state['sigma'],state['beta']))
    pj=g[9].parts(cycle(tc[te],state['kj'],derivative=True))[0]; arrays=[pj,reg]
    if bool(state['physical']):
        q=physical(tc,gw[ids],s); arrays.extend(g[9].parts(q[k][te])[0] for k in ('thermal','stability','interaction'))
    result=apply(b[te],combine(arrays,state['coeff']))
    amplitude=apply(b[te],float(state['amplitude_scalar'])*cycle(tc[te],state['amplitude_k']))
    # Labels are not opened and no parameters are fit in this command.
    with np.load(ROOT/'hybrid-reference.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['time'],tc[te])
        err=float(np.max(np.abs(result-f['pred']))); ae=float(np.max(np.abs(amplitude-f['amplitude'])))
    if max(err,ae)>1e-11: raise ValueError(f'Inference parity failed ({err}, {ae})')
    out=dict(hours=len(result),max_replay_error=err,amplitude_max_replay_error=ae,seconds=perf_counter()-tick,no_labels=True)
    write('replay',out); print(out,flush=True)


def lags():
    t,x,y,s,j,b,_=panel(True); gw=remap(x[...,2:],s); tc=t[j]; bh=b[...,2:].astype(float)
    tr,te,_,_=validation(tc); query=tc[te]; ij=j[te]; yt=y[...,2:].astype(float)
    g=grids(s); h=t.astype(int)%24; hb=tc.astype(int)%24; pref=(t>=E0)&(t<PURGE)
    def anomaly(a,h,m): return a-np.stack([a[m&(h==i)].mean(0) for i in range(24)])[h]
    a=anomaly(gw,h,pref); z=anomaly(yt,h,pref); p=anomaly(bh,hb,tr); r=z[ij]-p[te];
    rs={}; ls=(0,1,2,3,6,9,12); jj=np.stack([exact_index(t,query,k) for k in ls]); co=(jj>=0).all(0)
    def cc(v,w):
        vv=(v-v.mean((0,1,2))).reshape(-1,2); ww=(w-w.mean((0,1,2))).reshape(-1,2)
        return (np.sum(vv*ww,0)/np.sqrt(np.sum(vv*vv,0)*np.sum(ww*ww,0))).tolist()
    for lag,ix in zip(ls,jj):
        rs[str(lag)]=dict(available=int((ix>=0).sum()),common=int(co.sum()),
            gfs_wrf=cc(a[ix[co]],z[ij[co]]),gfs_r28=cc(a[ix[co]],p[te][co]),gfs_residual=cc(a[ix[co]],r[co]),
            gfs_residual_9=cc(g[9].parts(a[ix[co]])[0],g[9].parts(r[co])[0]))
    gaps=np.diff(t).astype(int); pts=np.flatnonzero(gaps>1)
    # Source integrity observations are descriptive, not evidence of a clock shift.
    import hashlib
    def repeats(a):
        last={}; out=[]
        for k,field in enumerate(a):
            key=hashlib.blake2b(np.ascontiguousarray(field).view('uint8'),digest_size=16).digest()
            if key in last and np.array_equal(a[last[key]],field): out.append([str(t[last[key]]),str(t[k])])
            else: last[key]=k
        return out
    report=dict(rows=len(t),duplicates=0,gaps=[dict(last_known=str(t[k]),next_known=str(t[k+1]),hours_missing=int(gaps[k]-1)) for k in pts],
        hours_missing=int(np.sum(gaps-1)),e0_hourly=int((tc<E1).sum()),e1_hourly=int(te.sum()),
        repeated_gfs=repeats(x),repeated_wrf=repeats(y),common_score_hours=int(np.sum(co & (query.astype(int)%3==0))),e1_hourly_comparison=rs)
    write('lags',report); print(rs,flush=True)
