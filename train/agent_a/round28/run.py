"""Fixed chronological RRR experiment; official prefix only, CPU."""
import argparse
import json
from time import perf_counter

import numpy as np

from train.agent_a.round27.baseline import DEV, load_prefix, score_mask
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal, provenance
from .baseline import CONTROL, KEYS, ROOT, baseline, read, sha, write
from .decomposition import Coarse, budget
from .evaluate import modes, oracle, stability, strata, summarize
from .features import DESIGNS, apply, make_design, raw
from .reduced_rank import estimator, fit, ridge_parts

ALPHAS=(.1,1.,10.); RANKS=(4,8,16,32); METHODS=('ridge','eof','rrr','pls')


def permute(rows,y,x,bank,repeat):
    rng=np.random.default_rng(100+repeat); out=[]; start=0
    for k,i in rows:
        q=y[start:start+len(i)]; t=bank[k].hours[i]; blocks=np.split(q,np.flatnonzero(np.diff(t//72))+1)
        shift=rng.integers(1,len(blocks)) if len(blocks)>1 else 0
        out.extend(blocks[shift:]+blocks[:shift]); start+=len(i)
    return np.concatenate(out)


def indices(bank,keys): return [(k,np.flatnonzero(score_mask(bank[k].times))) for k in keys]


def data(bank,grid,truth,raws,design,rows):
    x,state=make_design(raws,design,rows); y=np.concatenate([truth[k][i] for k,i in rows]); base=np.concatenate([grid.encode(bank[k].base[i,...,2:]) for k,i in rows]); return x,y,base,state


def inner(bank,grid,truth,raws,design):
    # All policies are frozen before C0, even when fitting C1/C2.
    a,b=indices(bank,['E0','E1']); ix=a[1]; split=bank['E0'].hours[ix[-1]]-96; early=ix[bank['E0'].hours[ix]<split-24]; late=ix[bank['E0'].hours[ix]>=split]; assert len(early)>32 and len(late)>0
    folds=[([('E0',early)],('E0',late)),([a],b)]; scores={}
    for train,(k,v) in folds:
        assert max(bank[j].times[i[-1]] for j,i in train)<bank[k].times[v[0]]
        x,y,base,state=data(bank,grid,truth,raws,design,train); z=apply(state,raws[k],design)[v]; t=truth[k][v]
        for a in ALPHAS:
            mu,mod=fit(x,y,a)
            for name in METHODS:
                for rank in (RANKS if name!='ridge' else (0,)):
                    co,_=estimator(x,y,mu,mod,name,rank,a); s=(name,rank,a); scores[s]=scores.get(s,0.)+float(np.square(t-mu-z@co).sum())
    selected={n:min((s for s in scores if s[0]==n),key=lambda s:scores[s]) for n in METHODS}
    return selected,{f'{n}/{r}/{a}':s for (n,r,a),s in scores.items()}


def record_model(k,design,km,train,state,coef,mean,mu_id,audit):
    dest=ROOT/'models'/f'{km}-{design}-{k}.npz'; dest.parent.mkdir(parents=True,exist_ok=True); payload=dict(**state,coef=coef,center=mean,train_time=train)
    if not audit: np.savez_compressed(dest,**payload)
    with np.load(dest,allow_pickle=False) as z:
        for n,v in payload.items(): np.testing.assert_allclose(z[n],v,rtol=1e-7,atol=1e-8)
        saved=dict(z)
    return saved,dict(sha256=sha(dest),mib=dest.stat().st_size/2**20,policy=list(mu_id),train_rows=len(train))


def run(d,bank,base_manifest,audit):
    tick=perf_counter(); summary={}; primary=None
    for km in (9,15,27):
        g=Coarse(d.static,km); g.check((bank['C0'].y-bank['C0'].base)[:11,...,2:]); truth={k:g.encode((b.y-b.base)[...,2:]) for k,b in bank.items()}; raw_bank=raw(d,bank,g)
        for design in (DESIGNS if km==9 else ('A',)):
            policy,cv=inner(bank,g,truth,raw_bank,design) if km==9 else (primary,{})
            if km==9 and design=='A': primary=policy
            out={}; ideal={}; diagnostics={}; bases={}; artifacts={}; speed_threshold={}; exact={}
            alpha0=policy['ridge'][2]
            for k in DEV:
                b=bank[k]; rows=indices(bank,KEYS[:KEYS.index(k)]); assert rows and max(bank[j].times[i[-1]] for j,i in rows)<b.times[0]
                x,y,base,state=data(bank,g,truth,raw_bank,design,rows); z=apply(state,raw_bank[k],design); m=score_mask(b.times)
                masked=np.column_stack([raw_bank[k][n][:23] for n in design]); from .features import transform
                np.testing.assert_allclose(transform(state,masked),z[:23],atol=1e-10)
                train=np.concatenate([bank[j].times[i].asi8 for j,i in rows]); assert train[-1]<b.times.asi8[0]; w=np.concatenate([np.hypot(bank[j].gfs[i,...,2],bank[j].gfs[i,...,3]).mean((1,2)) for j,i in rows]); speed_threshold[k]=float(np.quantile(w,.9))
                model={a:fit(x,y,a) for a in sorted({*([s[2] for s in policy.values()]),alpha0})}; diagnostics[k]={}
                def add(name,c): out.setdefault(name,{})[k]=c
                def em(name,method,rank,a):
                    mu,mod=model[a]; c,v=estimator(x,y,mu,mod,method,rank,a); f=mu+z@c; add(name,f)
                    if v is not None:
                        ideal.setdefault(name,{})[k]=oracle(truth[k],mu,v); diagnostics[k][name]=modes(truth[k][m],mu,f[m],v)
                        diagnostics[k][name]['spectrum']=mod[method][2][:32].tolist() if method!='pls' else []
                        bases.setdefault(name,{})[k]=v
                    else:
                        # Same affine space of the full ridge fit: row-space of its coefficient matrix.
                        _,s,vt=np.linalg.svd(c,full_matrices=False); vv=vt[s>max(1e-12,1e-10*s[0])]; ideal.setdefault(name,{})[k]=oracle(truth[k],mu,vv)
                    return c,mu
                for name in METHODS:
                    _,n,a=policy[name]; c,mu=em(name+'/selected',name,n,a)
                    if name=='rrr':
                        saved,meta=record_model(k,design,km,train,state,c,mu,policy[name],audit); saved_p=saved['center']+apply(saved,raw_bank[k],design)@saved['coef']; np.testing.assert_allclose(saved_p,out[name+'/selected'][k],atol=1e-9,rtol=0); artifacts[k]=meta
                    if name!='ridge' and km==9:
                        for r in RANKS: em(f'{name}/{r}',name,r,alpha0)
                add('mean-only',np.broadcast_to(y.mean(0),truth[k].shape))
                if km==9 and design=='A':
                    yy=y+base; mu,mod=fit(x,yy,alpha0,False); add('direct-WRF/ridge',mu+z@mod['ridge'][0]-g.encode(b.base[...,2:]))
                    # With fixed baseline offset the formerly direct objective is identical.
                    np.testing.assert_allclose((yy-base),y,atol=1e-12,rtol=0)
                    _,r,a=policy['rrr'];
                    for j in range(4):
                        yp=permute(rows,y,x,bank,j); m0,ms=fit(x,yp,a,False); cp,_=estimator(x,yp,m0,ms,'rrr',r,a); add('null/'+str(j),m0+z@cp)
                    if k!='C0':
                        old=indices(bank,DEV[:DEV.index(k)]); xx,yy,_,ff=data(bank,g,truth,raw_bank,design,old); zz=apply(ff,raw_bank[k],design)
                        for meth in ('rrr','eof','ridge'):
                            _,r,a=policy[meth]; u,ms=fit(xx,yy,a,False); co,_=estimator(xx,yy,u,ms,meth,r,a); exact.setdefault(meth,{})[k]=u+zz@co
            metrics={n:summarize(bank,g,truth,p,ideal.get(n)) for n,p in out.items()}; name=f'{km}/{design}'; diag=strata(bank,g,out['rrr/selected'],speed_threshold)
            pair={n:{f'{a}-{b}':stability(seq[a],seq[b]) for a,b in zip(DEV,DEV[1:])} for n,seq in bases.items()}
            summary[name]=dict(policy={n:list(p) for n,p in policy.items()},cv=cv,metrics=metrics,modal=diagnostics,subspace=pair,stability=diag,
                  same_chain_late={n:summarize(bank,g,truth,p) for n,p in exact.items()},models=artifacts)
            print(name,'rrr',metrics['rrr/selected']['delta'],'ridge',metrics['ridge/selected']['delta'],'eof',metrics['eof/selected']['delta'],flush=True)
    q=summary['9/A']['metrics']; r=q['rrr/selected']; gate=(r['delta']>max(0,q['ridge/selected']['delta'],q['eof/selected']['delta']) and r['worst_leave_one_week_out']>0
         and sum(w>0 for v in r['cuts'].values() for w in v['weekly'])>=4 and r['episode']['24']['wins']>.5*r['episode']['24']['n'] and r['rho'] is not None and r['rho']>=.10
         and summary['9/A']['same_chain_late']['rrr']['delta']>0)
    report=dict(budget=budget(bank),designs=summary,gates=dict(extension=gate),baseline_sha256=sha(ROOT/'base.json')); dest=ROOT/'result.json'
    if audit:
        old=read(dest); numeric_equal(json.loads(json.dumps(report,allow_nan=False)),old['results']); assert sha(ROOT/'modes.png')==old['figure_sha256']
    else:
        plot(summary['9/A'],ROOT/'modes.png')
        write(dest,dict(**{**provenance('ORACLE'),'control':CONTROL},results=report,seconds=perf_counter()-tick,peak_rss_mib=peak_mib(),figure_sha256=sha(ROOT/'modes.png')))
    print('R28 expansion gate',gate,flush=True)


def plot(rows,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    fig,ax=p.subplots(2,3,figsize=(12,6),layout='constrained')
    for j,k in enumerate(DEV):
        for method,style in [('eof','o-'),('rrr','s--')]:
            g=rows['modal'][k][f'{method}/32']; x=np.arange(1,len(g['r2_zero'])+1)
            ax[0,j].plot(x,np.array(g['energy_fraction'])*100,style,ms=3,label=method.upper()); ax[1,j].plot(x,g['r2_zero'],style,ms=3)
        ax[0,j].set(title=k,ylabel='Energía residual (%)'); ax[1,j].axhline(0,color='.3',lw=.7); ax[1,j].set(xlabel='Modo (orden del modelo)',ylabel='R² vs cero, OOF'); ax[0,j].legend()
    fig.savefig(path,dpi=140); p.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',action='store_true'); p.add_argument('--baseline-only',action='store_true'); a=p.parse_args(); d=load_prefix()
    bank,meta=baseline(d,audit=a.audit and a.baseline_only,generate=not (ROOT/'base.json').exists() and not a.audit)
    if not a.baseline_only: run(d,bank,meta,a.audit)


if __name__=='__main__': main()
