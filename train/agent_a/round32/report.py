"""Regenerate aggregate-only CSV from the completed local pilot artifacts."""
import csv
import json
from pathlib import Path

from train.agent_a.round27.baseline import read
from .common import ROOT, CUTS, summarize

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
CONTINUATION = {
    'continuation': {'B03': ('B03-relief','B03-uniform'), 'B06': ('B06-pooling','ridge'),
                     'C04': ('C04-derivative','ridge'), 'C06': ('C06-saddle','C06-centroid'),
                     'D05': ('D05-coregional','D05-independent')},
    'continuation2': {'E02': ('E02-shared','E02-separate'), 'E03': ('E03-dynamic','E02-shared'),
                      'E06': ('E06-regional','E06-local'), 'D08': ('D08-sparse','D08-lasso'),
                      'D12': ('D12-additive','D12-joint')},
    'continuation3': {'B11': ('B11-varying','B11-additive'), 'C09': ('C09-sky','C09-relief'),
                      'H01': ('H01-adaptive','H01-uniform'), 'K12': ('K12-stable','K12-pooled'),
                      'D03': ('D03-adaptive','D03-fixed')},
    'continuation4': {'C10': ('C10-coupled','C10-local'), 'K08': ('K08-coupled','K08-current'),
                      'F08': ('F08-terrain','F08-coordinate'), 'D09': ('D09-ARD','D09-common'),
                      'I08': ('I08-curvature','I08-isotropic')},
    'continuation5': {'F02': ('vicreg','view'), 'F10': ('mask','double'), 'I09': ('sam','double'),
                      'I10': ('swa','ema'), 'J05': ('cvae','double')},
    'continuation7': {'X02': ('X02-predicted','X02-hour'), 'E07': ('E07-global','E07-local'),
                      'E08': ('E08-latent','E08-pool'), 'H09': ('H09-terrain','H09-latitude'),
                      'D11': ('D11-sobolev','D11-flat')},
    'continuation8': {'B10': ('B10-functional','B10-additive'), 'B12': ('B12-extend','B12-clamp')},
    'b05': {'B05': ('B05-partial','B05-state')},
    'geometry2': {'C05': ('C05-directed','C05-symmetric'), 'C14': ('C14-directed','C14-radial'),
                  'C15': ('C15-balanced','C15-free'), 'H02': ('H02-adaptive','H02-uniform'),
                  'H04': ('H04-lift','H04-haar'), 'D06': ('D06-convolved','D06-uniform')},
    'distribution2': {'J02': ('flow','mse'), 'J03': ('diffusion','mse'), 'J04': ('matching','mse'),
                      'F11': ('nll','mse'), 'J07': ('J07-shrink','J07-mean'), 'D14': ('D14-natural','D14-mean')},
    'operators2': {k: (k+'-new', k+'-base') for k in ('E09','E10','K10','E15','E13','E12')},
    'tabicl_adapt': {'G09': ('adapted','frozen')},
    'transfer2': {k: (k+'-new',k+'-base') for k in ('I03','I12','F04','F05','D10','H10')},
    'bayes2': {'D01': ('D01-hard','D01-trees'), 'D02': ('D02-soft','D01-hard'), 'J10': ('J10-learned','J10-shared'),
               **{k: (k+'-new',k+'-base') for k in ('J06','F03','F09')}},
    'robust2': {k: (k+'-new',k+'-base') for k in ('I01','I11','F13','I07','F12','I05','I06')},
    'hybrids2': {k: (k+'-new',k+'-base') for k in ('C12','C13','K09','K07','K05','K04','E11','E04')},
    'structure2': {k: (k+'-new',k+'-base') for k in ('H05','H07','H08','J09','K01','K03','F14','J08')},
}
FIELDS = ('id','configuration','state','panel','control','score','rmse_rh','rmse_t','rmse_u','rmse_v',
          'delta_control','delta_r28','seconds','decision')


def rows():
    sh = read(ROOT/'shift.json')
    for id_ in ('A01','A02','A03','A05','A06'):
        yield (id_,'shift','VERIFIED','early-diagnostic','',*(['']*7),round(sh['seconds'],3),'Descriptivo; no candidato')
    ma=read(ROOT/'matched.json')
    yield ('X01','matched','VERIFIED','early-diagnostic','',*(['']*7),round(ma['seconds'],3),'Descriptivo; no candidato')
    path = ROOT/'continuation6.json'
    if path.exists():
        diag = read(path)
        for id_ in ('A04','A07','A08','A09','A10'):
            seconds = sum(diag['seconds'][k][id_] for k in CUTS)
            yield (id_,f'continuation6:{id_}','VERIFIED','E0/E1 diagnostic','',*(['']*7),
                   round(seconds,3),'Descriptivo; no candidato')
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
    for file, arms in CONTINUATION.items():
        path = ROOT/f'{file}.json'
        if not path.exists():
            continue
        z = read(path); p = z['panel']; base = p['r28']['score']
        for id_, (n,c) in arms.items():
            w = p[n]; s = w['score']; delta = s-base
            cuts = [z['rows'][k] for k in CUTS]
            wins = sum(v > 0 for a in cuts for v in a[n]['episodes']['168'])
            forward = all(summarize([a[n]['sse']])['score'] > summarize([a['r28']['sse']])['score'] for a in cuts)
            advance = delta >= .002 and s > p[c]['score'] and forward and wins >= 3
            reason = 'Pasa puerta temprana; falta verificación' if advance else 'No pasa puerta temprana'
            yield (id_,n,'PROMISING' if advance else 'REJECTED','E0/E1',c,
                   *[round(v,9) for v in (s,*w['rmse'],s-p[c]['score'],delta)],
                   round(sum(z['seconds'][k][n] for k in CUTS),3),reason)
        for n in sorted(p.keys() - {v[0] for v in arms.values()}):
            w = p[n]; delta = w['score']-base
            yield ('CONTROL',f'{file}:{n}','VERIFIED','E0/E1','r28',
                   *[round(v,9) for v in (w['score'],*w['rmse'],delta,delta)],'','Comparador')


if __name__=='__main__':
    own=Path(__file__).parent
    result=list(rows())
    with (own/'RESULTS.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f,lineterminator='\n'); out.writerow(FIELDS); out.writerows(result)
    path=own/'RESEARCH_QUEUE.json'
    queue=json.loads(path.read_text(encoding='utf-8'))
    queue['families'].setdefault('X',{})['X01']='Sensibilidad del emparejamiento al caliper y reciprocidad'
    if (ROOT/'continuation7.json').exists():
        queue['families']['X']['X02']='Pendiente transversal residual T condicionada por GFS'
    checkpoints={
        'G01':('BLOCKED_LICENSE','Sin licencia integral acreditada para código DPOT'),
        'G03':('BLOCKED_LICENSE','MIT del código no acredita pesos MPP de Drive'),
        'G05':('BLOCKED_DEPENDENCY','Ruta local Turing no verificada'),
        'G06':('BLOCKED_PROVENANCE','Inventario de preentrenamiento real sin acreditar'),
        'G07':('BLOCKED_DEPENDENCY','Torch CPU aislado verificado; CUDA, runner y elegibilidad pendientes'),
        'G10':('BLOCKED_LICENSE','Uso de competición no comercial explícito; producto no acreditado'),
        'G11':('BLOCKED_LICENSE','Licencia de pesos no comercial, producto pendiente'),
        'G12':('BLOCKED_PROVENANCE','Configuración pública MERRA-2, no se acredita ausencia de auxiliares'),
        'G14':('BLOCKED_PROVENANCE','TTM r2, TimesFM 2.5 y MOMENT Small: no se acredita inventario geotemporal exacto para el uso autorizado'),
        'G15':('BLOCKED_LICENSE','SwinIR-S real DIV2K: licencia del código acreditada; sin permiso o hash específico del peso en el release examinado'),
        'K06':('BLOCKED_LICENSE','Ningún backbone físico previsto DPOT/MPP/Poseidon supera el gate de código/pesos'),
    }
    for id_, (gate, reason) in checkpoints.items():
        queue['overrides'].setdefault(id_,{}).update(state='BLOCKED',conformity=gate,reason=reason,
                                                    next='Solo reabrir con evidencia verificable')
    if (ROOT/'tabicl_adapt.json').exists() and (ROOT/'operators2.json').exists():
        queue['overrides'].setdefault('K02',{}).update(state='BLOCKED',novelty='PARTIAL_OVERLAP',conformity='PASS',
            reason='No cumple la condición del catálogo: DeepONet y TabICL no muestran señal ni complementariedad verificable',
            next='Solo reabrir si alguno de los componentes muestra señal o una ablación previa demuestra complementariedad')
    resumed = {id_ for arms in CONTINUATION.values() for id_ in arms}
    for id_, name, state, _, ctrl, score, *tail in result:
        if id_=='CONTROL': continue
        entry=queue['overrides'].setdefault(id_,{})
        entry.setdefault('novelty','PARTIAL_OVERLAP'); entry.setdefault('estimated_minutes',5)
        entry.update(configuration=name,state=state,conformity='PASS',control=ctrl or None,score=score or None,
                     rmse=tail[:4] if score else None,delta=tail[5] if score else None,seconds=tail[6],reason=tail[7],
                     next=('Verificar señal' if state=='PROMISING' else 'Sin escalamiento con este diseño')
                     if score else 'Diagnóstico de sensibilidad, no ajuste')
        if id_ in resumed:
            entry['delta_control'] = tail[4]
    path.write_text(json.dumps(queue,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
