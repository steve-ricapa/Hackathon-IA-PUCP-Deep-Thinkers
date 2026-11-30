"""Regenerate aggregate-only CSV from the completed local pilot artifacts."""
import csv
import json
from pathlib import Path

from train.agent_a.round27.baseline import read
from .common import ROOT, CUTS

ARMS = {
    'seasonal': {'B01': ('solar-interaction/blend','fixed/blend'), 'B02': ('solar-interaction/blend','solar-additive/blend'),
                 'B04': ('trend-interaction/blend','trend-additive/blend'), 'B08': ('diurnal-interaction/blend','diurnal-additive/blend')},
    'terrain': {'C01': ('terrain-elliptic','uniform-elliptic'), 'C08': ('solar-shadow','solar-clear'),
                'H03': ('terrain-16','uniform-16')},
    'stats': {'D07': ('rfm4/blend','krr4/blend'), 'D15': ('sensitivity4/blend','ridge4/blend'),
              'F06': ('cycle4/blend','ridge4/blend')},
    'neural': {'E01': ('trunk/blend','free/blend'), 'I02': ('dro/blend','free/blend'), 'J01': ('mdn/blend','mixture-mse/blend')},
    'hybrid': {'C03': ('potential16/blend','scalar16/blend'), 'K11': ('support/blend','krr/blend')},
}
FIELDS = ('id','configuration','state','panel','control','score','rmse_rh','rmse_t','rmse_u','rmse_v',
          'delta_control','delta_r28','seconds','decision')


def rows():
    sh = read(ROOT/'shift.json')
    for id_ in ('A01','A02','A03','A05','A06'):
        yield (id_,'shift','VERIFIED','early-diagnostic','',*(['']*7),round(sh['seconds'],3),'Descriptivo; no candidato')
    for file, arms in ARMS.items():
        z=read(ROOT/f'{file}.json'); p=z['panel']; base=p['r28']['score']
        for id_,(n,c) in arms.items():
            w=p[n]; score=w['score']; delta=score-base; seconds=[z['seconds'][k] for k in CUTS]
            real=sum(t[n.split('/')[0]] if isinstance(t,dict) else t for t in seconds)
            yield (id_,n,'REJECTED','E0/E1',c,*map(lambda v: round(v,9),(score,*w['rmse'],score-p[c]['score'],delta)),round(real,3),'No supera R28')
        for n in p:
            if (n=='r28' or '/blend' in n or file=='terrain') and n not in {v[0] for v in arms.values()}:
                w=p[n]; score=w['score']
                yield ('CONTROL',f'{file}:{n}','VERIFIED','E0/E1','r28',
                       *map(lambda v:round(v,9),(score,*w['rmse'],score-base,score-base)),'','Comparador')


if __name__=='__main__':
    own=Path(__file__).parent
    result=list(rows())
    with (own/'RESULTS.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f,lineterminator='\n'); out.writerow(FIELDS); out.writerows(result)
    path=own/'RESEARCH_QUEUE.json'
    queue=json.loads(path.read_text(encoding='utf-8'))
    for id_, name, state, _, ctrl, score, *tail in result:
        if id_=='CONTROL': continue
        entry=queue['overrides'].setdefault(id_,{})
        entry.setdefault('novelty','PARTIAL_OVERLAP'); entry.setdefault('estimated_minutes',5)
        entry.update(configuration=name,state=state,conformity='PASS',control=ctrl or None,score=score or None,
                     rmse=tail[:4] if score else None,delta=tail[5] if score else None,seconds=tail[6],reason=tail[7],
                     next='Sin escalamiento con este diseño' if score else 'Diagnóstico de sensibilidad, no ajuste')
    path.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
