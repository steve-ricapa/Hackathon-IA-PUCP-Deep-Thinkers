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
    'graph': {'E05': ('learned/blend','fixed/blend')},
    'meta': {'F15': ('meta/blend','zero/blend')},
    'transport': {'C02': ('rh-shift','rh-anchor'), 'C11': ('vap-shift','vap-anchor')},
    'nonstationary': {'D04': ('gibbs8/blend','krr8/blend'), 'D13': ('local/blend','ridge8/blend'),
                      'H06': ('sparse/blend','ridge8/blend')},
    'geodesic': {'C07': ('topo','raw')},
    'controlled': {'E14': ('continuous/blend','discrete/blend')},
    'gradient': {'I04': ('pcgrad/blend','erm/blend')},
    'predictive': {'F01': ('predictive/blend','pc8/blend')},
}
FIELDS = ('id','configuration','state','panel','control','score','rmse_rh','rmse_t','rmse_u','rmse_v',
          'delta_control','delta_r28','seconds','decision')


def rows():
    sh = read(ROOT/'shift.json')
    for id_ in ('A01','A02','A03','A05','A06'):
        yield (id_,'shift','VERIFIED','early-diagnostic','',*(['']*7),round(sh['seconds'],3),'Descriptivo; no candidato')
    ma=read(ROOT/'matched.json')
    yield ('X01','matched','VERIFIED','early-diagnostic','',*(['']*7),round(ma['seconds'],3),'Descriptivo; no candidato')
    hu=read(ROOT/'humidity.json'); p=hu['panel']
    for id_,name,control in [('B07','current','solar'),('B09','trailing','current')]:
        s=p[name]['score']; values=(s,*p[name]['rmse'],s-p[control]['score'],s-p['r28']['score'])
        yield (id_,name,'REJECTED','E1 OOF',control,*[round(v,9) for v in values],round(hu['seconds'],3),'No supera R28')
    for file, arms in ARMS.items():
        z=read(ROOT/f'{file}.json'); p=z['panel']; base=p['r28']['score']
        for id_,(n,c) in arms.items():
            w=p[n]; score=w['score']; delta=score-base; seconds=[z['seconds'][k] for k in CUTS]
            real=sum(t[n.split('/')[0]] if isinstance(t,dict) else t for t in seconds)
            yield (id_,n,'REJECTED','E0/E1',c,*map(lambda v: round(v,9),(score,*w['rmse'],score-p[c]['score'],delta)),round(real,3),'No supera R28')
        for n in p:
            if (n=='r28' or '/blend' in n or file in ('terrain','transport')) and n not in {v[0] for v in arms.values()}:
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
    queue['families'].setdefault('X',{})['X01']='Sensibilidad del emparejamiento al caliper y reciprocidad'
    checkpoints={
        'G01':('BLOCKED_LICENSE','Sin licencia integral acreditada para código DPOT'),
        'G03':('BLOCKED_LICENSE','MIT del código no acredita pesos MPP de Drive'),
        'G05':('BLOCKED_DEPENDENCY','Ruta local Turing no verificada'),
        'G06':('BLOCKED_PROVENANCE','Inventario de preentrenamiento real sin acreditar'),
        'G07':('BLOCKED_DEPENDENCY','Torch CPU aislado verificado; CUDA, runner y elegibilidad pendientes'),
        'G10':('BLOCKED_LICENSE','Uso de competición no comercial explícito; producto no acreditado'),
        'G11':('BLOCKED_LICENSE','Licencia de pesos no comercial, producto pendiente'),
        'G12':('BLOCKED_PROVENANCE','Configuración pública MERRA-2, no se acredita ausencia de auxiliares'),
    }
    for id_, (gate, reason) in checkpoints.items():
        queue['overrides'].setdefault(id_,{}).update(state='BLOCKED',conformity=gate,reason=reason,
                                                   next='Solo reabrir con evidencia verificable')
    for id_, name, state, _, ctrl, score, *tail in result:
        if id_=='CONTROL': continue
        entry=queue['overrides'].setdefault(id_,{})
        entry.setdefault('novelty','PARTIAL_OVERLAP'); entry.setdefault('estimated_minutes',5)
        entry.update(configuration=name,state=state,conformity='PASS',control=ctrl or None,score=score or None,
                     rmse=tail[:4] if score else None,delta=tail[5] if score else None,seconds=tail[6],reason=tail[7],
                     next='Sin escalamiento con este diseño' if score else 'Diagnóstico de sensibilidad, no ajuste')
    path.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
