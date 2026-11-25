"""Recompute and print completed runs; never open C3 before the freeze."""
from .run import A, DEV, checked, contract, fold, measure, pooled, read, load_dataset


def main():
    _,_,cuts=contract(); d=load_dataset(); score={}; seconds=0.; waits=0.
    for p in sorted((A/'runs').glob('*/*/C*/summary.json')):
        c=p.parent.name
        if c not in DEV: continue
        f=fold(d,cuts[c]); r=read(p); pred=checked([p.with_name('prediction.npz')],f)[0]; m=measure(pred,f)
        outer=r['outer']; inner=r['inner']; assert m==outer['rows'][-1]['metrics'] and inner['epoch']==outer['epoch']
        name='/'.join(p.relative_to(A/'runs').parts[:2]); score.setdefault(name,{})[c]=m
        seconds+=inner['training_s']+outer['training_s']; waits+=inner['wait_s']+outer['wait_s']
        print(name,c,outer['epoch'],f'{m["official"]:.6f}',[round(x,4) for x in m['rmse']],outer['parameters'],round(outer['training_s'],2),outer['peak_mib'])
    for n,s in score.items():
        if set(s)==set(DEV): print('pooled',n,pooled(list(s.values())))
    for filename in ('screen.json','confirmed.json'):
        path=A/filename
        if path.exists():
            r=read(path)
            for k,s in r['blends'].items(): print(filename,k,'pooled blends',{w:round(pooled(list(v.values()))['official'],6) for w,v in s.items()})
    print('Train seconds:',round(seconds,2),'lock wait:',round(waits,2))


if __name__=='__main__': main()
