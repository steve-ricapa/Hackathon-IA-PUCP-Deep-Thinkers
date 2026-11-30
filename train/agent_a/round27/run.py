"""Offline R27 entry point. Audits reconstruct and compare; never train a GPU model."""
import argparse
from time import perf_counter

from .baseline import DEV, ROOT, load_bank, read
from .evaluate import combine, report_file, result

STAGES=('baseline','alignment','terrain_state','assimilation','integration','sensitivity')


def stage(name,pack,audit):
    if name=='baseline':
        from .diagnostics import h0
        return h0(*pack,audit=audit)
    if name=='alignment':
        from . import alignment
        return alignment.run(pack[0],audit)
    if name=='terrain_state':
        from . import terrain_state
        return terrain_state.run(pack[0],pack[2],audit)
    if name=='assimilation':
        from . import assimilation
        return assimilation.run(pack[0],audit)
    if name=='sensitivity':
        from . import sensitivity
        return sensitivity.run(pack[0],audit)
    raise ValueError(name)


def integration(bank,audit):
    """Read three serialized forward models, never warp targets or projected WRF states."""
    import numpy as np
    from . import alignment,terrain_state,assimilation
    from .geometry import axes
    from .evaluate import sha
    tick=perf_counter(); docs={n:read(ROOT/f'{n}.json') for n in STAGES[1:4]}; labels={'alignment':alignment.PRIMARY,'terrain_state':terrain_state.PRIMARY,'assimilation':assimilation.PRIMARY}
    w=alignment.Warp(*axes(bank['C0'].static)); preds={n:{} for n in labels}
    def read_state(directory,row):
        assert row['kind']=='CAUSAL' and not row['uses_eval_wrf']
        path=ROOT/directory/row['path']; assert sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as z: return dict(z)
    for k,b in bank.items():
        if k=='P0': continue
        da=docs['alignment']['results']['models'][k]; st=read_state('h1',da); preds['alignment'][k]=alignment.predict(st,b.gfs,b.hours,b.base,w)[0]
        dt=docs['terrain_state']['results']['parameters'][k]['model']; st=read_state('h2',dt); preds['terrain_state'][k]=terrain_state.predict(st['theta'],b.gfs,b.times,b.base,b.static)[0]
        dm=docs['assimilation']['results']['state'][k]['16']['model']; st=read_state('h3',dm); preds['assimilation'][k]=assimilation.predict(st,b.gfs,b.hours,b.base)[0]
    rows={n:docs[n]['results']['causal'][key] for n,key in labels.items()}; p,diag=combine(bank,preds,rows)
    inspect={}
    from .diagnostics import corr
    from .baseline import score_mask
    for ni,n in enumerate(preds):
        for j in list(preds)[:ni]:
            a=np.concatenate([(preds[n][k][score_mask(bank[k].times)]-bank[k].y[score_mask(bank[k].times)]).reshape(-1,4) for k in DEV]); e=np.concatenate([(preds[j][k][score_mask(bank[k].times)]-bank[k].y[score_mask(bank[k].times)]).reshape(-1,4) for k in DEV]); inspect[f'{n}-{j}']=corr(a,e)
    r=result(bank,{k:p[k] for k in DEV},'CAUSAL'); early=result(bank,{'E1':p['E1']},'CAUSAL')
    payload=dict(blend=r,early_E1_only=early,diagnostics=diag,error_corr=inspect,model_manifests={n:sha(ROOT/f'{n}.json') for n in labels})
    print('Integration',r['pooled'],'delta',r['delta'],flush=True)
    return report_file('integration',payload,audit,perf_counter()-tick,kind='CAUSAL')


def main(fixed=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',nargs='?',choices=STAGES)
    p.add_argument('--audit',action='store_true'); p.add_argument('--all',action='store_true'); sep=p.add_mutually_exclusive_group(); sep.add_argument('--oracle',action='store_true'); sep.add_argument('--causal',action='store_true'); a=p.parse_args()
    names=(fixed or a.stage,) if fixed or a.stage else STAGES
    bank=load_bank(refresh=a.audit and 'baseline' in names)
    for name in names:
        if name=='integration': integration(bank[0],a.audit)
        else:
            out=stage(name,bank,a.audit)
            if isinstance(out,tuple):
                for group in (('oracles',) if a.oracle else ('causal',) if a.causal else ('oracles','causal')):
                    for n,r in out[0][group].items(): print(name,group,n,round(r['pooled']['official'],9),round(r['delta'],9),flush=True)


def one(name): return main(name)


if __name__=='__main__': main()
