"""Re-score available predictions and pair 3/7-day blocks against the historical CNN."""
import json

from train.shared.data import load_dataset
from .integrate import A, I, DEV, ROOT, blocks, checked, contract, fold, historic, measure, pooled, read, write


def main():
    _,_,cuts=contract(); ds=load_dataset(); report={}; baselines={}; run_count=0; gpu=0.; waits=0.
    for p in (A/'runs').glob('*/*/*/*/summary.json'):
        s=read(p); run_count+=1; gpu+=s['seconds']; waits+=s['wait_s']
    frozen=(A/'DEVELOPMENT.json').is_file()
    for c in DEV:
        f=fold(ds,cuts[c]); base=historic(c,f)
        baselines[c]={k:measure(v,f) for k,v in base.items()}
        for p in sorted((A/'runs').glob(f'*/*/{c}/outer/summary.json')):
            key=p.parents[3].name; seed=p.parents[2].name
            pred=checked([p.with_name('prediction.npz')],f)[0]; actual=measure(pred,f); s=read(p)
            assert s['metrics']==actual
            inner=p.parents[1]/'inner'; h=[json.loads(x) for x in (inner/'history.jsonl').read_text().splitlines()]
            ss=[r for r in h if 'metrics' in r]; best=max(ss,key=lambda r:r['metrics']['official']); last=ss[-1]
            assert s['epoch']==best['epoch']
            report.setdefault(f'{key}/seed{seed}',{})[c]=dict(metrics=actual,epoch=s['epoch'],parameters=s['parameters'],
                gpu_seconds=s['seconds'],vram_mib=s['vram_mib'],inner=dict(score_delta_last=last['metrics']['official']-best['metrics']['official'],loss_delta_last=last['loss']-best['loss']),
                blocks=blocks(pred,base['starter_mean3'],f))
    for name,rs in report.items():
        ms={c:x['metrics'] for c,x in rs.items()}
        print(name,[(c,round(m['official'],6),[round(x,4) for x in m['rmse']]) for c,m in ms.items()],
              f'pooled={pooled(list(ms.values()))["official"]:.6f}' if set(ms)==set(DEV) else 'partial')
    for n in baselines[DEV[0]]:
        if all(n in baselines[c] for c in DEV): print(n,pooled([baselines[c][n] for c in DEV]))
    print('Completed fits (inner + outer):',run_count,'GPU seconds:',round(gpu,2),'lock wait seconds:',round(waits,2))
    info=dict(baselines=baselines,runs=report,fits=run_count,train_seconds=gpu,wait_seconds=waits)
    if frozen: info['confirmation']=read(A/'confirmation.json')
    if (I/'report.json').is_file(): info['integration']=read(I/'report.json'); print(info['integration'])
    write(A/'audit.json',info)


if __name__=='__main__': main()
