"""H01–H04: information ceilings, never used by candidate inference."""
import numpy as np
from train.agent_a.round33.data import S
from train.agent_a.round34.solar_geometry import solar
from .circular import polar_oracles,speed,turn,CALM
from .events import labels,tiles,reduce

UV=S[2:]


def synthesis(b,p,g):
    out=b.astype(float,copy=True); out[...,2:]+=g.up(p-g.down(b[...,2:].astype(float))); return out


def add(b,d):
    r=b.astype(float,copy=True); r[...,2:]+=d; return r


def metrics(t,b,y,p,g,ev=None):
    b,y,p=(np.asarray(z,dtype=float) for z in (b,y,p))
    se=((p-y)**2).sum((1,2)); bs=((b-y)**2).sum((1,2)); q,a=p[...,2:],y[...,2:]; v=b[...,2:]
    def stat(s):
        rm=np.sqrt(s.sum(0)/(len(s)*b.shape[1]*b.shape[2])); return float(1-np.mean(rm/S)),rm.tolist()
    sc,rm=stat(se); base=stat(bs)[0]; e=(q-a)/UV; e0=(v-a)/UV
    p0=g.parts(e0); pp=g.parts(e); ar=g.area[...,None]
    c=[float(np.sum(ar*j*j)) for j in pp]; c0=[float(np.sum(ar*j*j)) for j in p0]; ok=(np.minimum(speed(q),speed(v))>=CALM)&(speed(a)>=CALM)
    midnight=t.astype('datetime64[D]').astype('datetime64[h]'); anchor=np.where(t<np.datetime64('2024-04-21'),np.datetime64('2024-04-07','h'),np.datetime64('2024-04-21','h'))
    hours=(t-anchor).astype(int); w=(anchor+(hours//168*168).astype('timedelta64[h]')).astype(int)
    ep=(anchor+(hours//72*72).astype('timedelta64[h]')).astype(int); h=(t-midnight).astype(int)
    def group(ids, time=True):
        ans={}
        for k in np.unique(ids):
            m=ids==k; z=stat(se[m])[0]-stat(bs[m])[0]
            ans[str(t[m][0]) if time else str(k)]=dict(n=int(m.sum()),delta=z,excluded=(stat(se[~m])[0]-stat(bs[~m])[0]) if (~m).any() else None)
        return ans
    out=dict(score=sc,rmse=rm,delta=sc-base,hours=len(t),sse_uv_norm=float(np.sum(e*e)),
         speed_rmse=float(np.sqrt(np.mean((speed(q)-speed(a))**2))),angular_mae=float(np.abs(turn(q[ok],a[ok])).mean()) if ok.any() else None,
         angular_base=float(np.abs(turn(v[ok],a[ok])).mean()) if ok.any() else None,angle_n=int(ok.sum()),
         coarse_fine_sse9=c,coarse_fine_baseline=c0,coarse9_recovered=1-c[0]/c0[0],
         margin_to_060=.60-sc,margin_recovered=(sc-base)/(.60-base),week=group(w),ep72=group(ep),utc=group(h,False))
    if ev is not None:
        for k,m in [('event',ev['event']),('other_valid',ev['good']&~ev['event'])]:
            x=g.down(q-a)[m]/UV; out[k]=dict(n=int(m.sum()),rmse=np.sqrt(np.mean((x*UV)**2,0)).tolist() if len(x) else None,
                     sse=float(np.sum(x*x)))
    return out


def audit_dp(g,shape):
    z=np.random.default_rng(3501).normal(size=(2,*shape,2)); q,f=g.parts(z); a=g.area[...,None]
    np.testing.assert_allclose(g.down(g.up(g.down(z))),g.down(z),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(q+f,z,rtol=0,atol=1e-12)
    np.testing.assert_allclose(g.down(f),0,atol=1e-12)
    cross=float(np.sum((q*f)*a)); assert abs(cross)<1e-12
    return dict(coarse_shape=list(g.shape),orthogonal_cross=cross)


def patch_oracles(t,y,b,g,all_t,all_y,ids,solar_pm,s):
    from train.agent_a.round16.operators import Grid
    meshes={k:Grid(s,k) for k in (9,15,27)}; audit={k:audit_dp(p,s['dem'].shape) for k,p in meshes.items()}
    bu,yt=b[...,2:].astype(float),y[...,2:].astype(float); ya=all_y[...,2:].astype(float)
    d=meshes[9].down(ya); loc={k:v[ids] for k,v in labels(all_t,d).items()}; m=tiles(g.shape)
    reg={k:v[ids] for k,v in labels(all_t,d,m).items()}; cohort=reg['event'][:,m]
    dt=np.mean(solar_pm,(1,2))>.5
    masks={'all':np.ones(len(t),bool),'E0':t<np.datetime64('2024-04-21'),'E1':t>=np.datetime64('2024-04-21')}
    scores={k:{} for k in masks}
    def record(name,p):
        for k,use in masks.items(): scores[k][name]=metrics(t[use],b[use],y[use],p[use],g)
    record('R28',b)
    for name,p in zip(('direction_full','speed_full'),polar_oracles(bu,yt)): record(name,add(b,p-bu))
    for k,gr in meshes.items():
        bc,yc=gr.down(bu),gr.down(yt); fd=gr.parts(bu)[1]; fy=gr.parts(yt)[1]
        for kind,vec in zip(('direction','speed'),polar_oracles(bc,yc)): record(f'{kind}_{k}km',synthesis(b,vec,gr))
        for kind,vec in zip(('direction','speed'),polar_oracles(fd,fy)): record(f'{kind}_fine{k}',add(b,gr.parts(vec-fd)[1]))
    bc=g.down(bu); yc=g.down(yt); direct,_=polar_oracles(bc,yc)
    evfields={'cell_turn':loc['event'], 'regional_turn':cohort,'regional_turn_pm':cohort&dt[:,None,None],
              'any_cell_pm':loc['event']&dt[:,None,None],'all_pm':np.broadcast_to(dt[:,None,None],bc.shape[:-1])}
    full_local={k:v[ids] for k,v in labels(all_t,ya).items()}
    for k,pick in evfields.items():
        record('perfect_'+k,synthesis(b,np.where(pick[...,None],yc,bc),g))
        record('perfect_direction_'+k,synthesis(b,np.where(pick[...,None],direct,bc),g))
    record('perfect_full_cell_turn_pm',add(b,np.where((full_local['event']&dt[:,None,None])[...,None],yt-bu,0)))
    record('perfect_full_pm',add(b,np.where(dt[:,None,None,None],yt-bu,0)))
    coarse=g.parts((bu-yt)/UV)[0]; loc_sq=(coarse*coarse)*g.area[...,None]; err=((bu-yt)/UV)**2
    ebc=bc-yc
    categories=dict(calm_truth=speed(yt)<CALM,calm_baseline=speed(bu)<CALM,
        both_noncalm=(speed(yt)>=CALM)&(speed(bu)>=CALM),V_sign_missed=(np.abs(bu[...,1])<.3)&(np.abs(yt[...,1])>=1),
        V_wrong_sign=(np.sign(bu[...,1])!=np.sign(yt[...,1]))&(np.abs(yt[...,1])>=1),
        pm=solar_pm,turn=full_local['event'],pm_turn=full_local['event']&solar_pm)
    for j in range(4):
        from .circular import sector
        categories[f'sector{j}']=sector(yt,4)==j
    for k, q in zip(('speed_lt1','speed_1_3','speed_gt3'),(speed(yt)<1,(speed(yt)>=1)&(speed(yt)<3),speed(yt)>=3)): categories[k]=q
    from train.agent_a.round34.diagnostics import terrain
    for k,v in terrain(s)[-1].items(): categories[k]=np.broadcast_to(v,err.shape[:-1])
    concentration={}
    for nm,use in masks.items():
        tot=err[use].sum((0,1,2)); cr=np.sum((ebc[use]/UV)**2,axis=(0,1,2));
        concentration[nm]=dict(
            full={k:dict(pixels=int(z[use].sum()),frac=(err[use][z[use]].sum(0)/tot).tolist()) for k,z in categories.items()},
            coarse_cells={k:dict(cells=int(z[use].sum()),frac=(np.sum((ebc[use][z[use]]/UV)**2,axis=0)/cr).tolist()) for k,z in evfields.items()},
            coherent_regions=dict(valid=int(reg['good'][use].sum()),events=int(reg['event'][use].sum()),
                events_pm=int((reg['event'][use]&dt[use,None]).sum()),counts_per_tile=reg['event'][use].sum(0).tolist()),
            official_coarse_fraction=float(loc_sq[use].sum()/sum(np.sum(g.area[...,None]*z*z) for z in g.parts((bu[use]-yt[use])/UV))))
    # Consecutive scored events: missing timestamps split each episode, never bridge them.
    duration={}
    for k in range(reg['event'].shape[1]):
        times=t[reg['event'][:,k]]; cuts=np.split(times,np.flatnonzero(np.diff(times).astype(int)!=3)+1)
        for z in cuts:
            if len(z): duration[str(len(z))]=duration.get(str(len(z)),0)+1
    return dict(scores=scores,concentration=concentration,dp=audit,coherent_episode_hours_by_steps=duration)
