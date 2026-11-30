"""Official-prefix-only R29 experiment. Never opens the legacy final loaders."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from train.agent_a.gpu import gpu_lock
from train.agent_a.round27.baseline import CUTS, DEV, NS, array_hash, load_prefix, read, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal
from train.agent_a.round28.baseline import baseline, ROOT as R28
from train.shared.metrics import OFFICIAL_SCALE
from .evaluate import compare, evaluate, metric, official
from .fit import ENC, JOINT, PRE, learned, predict, statistical, train
from .model import Inputs, Model, gfs_field, hourly, lag, nchw

EARLY = tuple(CUTS)[:3]
BOUNDS = {'S0': ('2024-03-10','2024-03-24'), **CUTS}
SCALES = (9,15,27)
ARMS = ('A','B','C','D','E','F','A+','C-match','C-aux')
# Absolute normalized T is ~140 in float32; projection subtracts two such fields.
FP32_ATOL = 1e-4
ROOT = Path('.private/experiments/round29')
SOURCE = Path(__file__).parent


def check_oof(time, expected, fit_end, z, shape):
    np.testing.assert_array_equal(time, expected)
    if not len(time) or fit_end >= time[0] or z.shape != (len(time),4,*shape) or not np.isfinite(z).all():
        raise ValueError('Invalid coarse OOF block')


def verify_geometry(inp, true, coarse, va):
    with torch.no_grad():
        c = coarse[va[:8]]; y = true[va[:8]]; op = inp.op
        pc, f = op.up(c), op.fine(y)
        errors = [float(t.abs().max()) for t in (op.down(pc)-c,op.down(f),pc+f-y)]
    assert max(errors) < FP32_ATOL
    return errors


class Campaign:
    def __init__(self, args):
        self.seed, self.device, self.audit = args.seed,args.device,args.audit
        self.root = ROOT/f'seed{args.seed}-{args.device}'
        d = load_prefix()
        self.h = d.times.asi8//NS; self.static = d.static
        self.x = gfs_field(d.x,d.static)
        self.y = nchw(d.y/OFFICIAL_SCALE)
        self.base, _ = baseline(d)
        self.control_sha = sha(R28/'base.json')
        self.code = {p.name:sha(p) for p in [*(SOURCE/n for n in ('model.py','fit.py','evaluate.py','run.py','PLAN.md'))]}
        self.prefix = array_hash(d.times.asi8,d.x,d.y,*(d.static[k] for k in sorted(d.static)))

    def fold(self, k, km):
        dates = [pd.Timestamp(s,tz='UTC').value//NS for s in BOUNDS[k]]
        n, stop = np.searchsorted(self.h, dates)
        tr, va = np.arange(n), np.arange(n, stop)
        assert 0 < tr[-1] < va[0] and self.h[tr[-1]] < dates[0] <= self.h[va[0]] < dates[1]
        h = self.h[:stop]
        s = {k:hourly(a,h%24,n) for k,a in [('cx',self.x),('cy',self.y)]}
        inp = Inputs(self.x[:stop],h,self.static,km,s,self.device)
        true = torch.as_tensor(self.y[:stop],device=self.device)
        coarse = inp.op.down(true)
        path = self.root/k/str(km)
        meta = dict(cut=k, km=km, seed=self.seed, train_end=int(h[n-1]), train_rows=int(n),
                    clock_sha=array_hash(h[:n]), statistics_sha=array_hash(s['cx'],s['cy']),
                    data_prefix_sha=self.prefix, code=self.code, torch=torch.__version__)
        return inp,true,coarse,tr,va,path,meta

    def model(self, grouped=False): return Model(self.seed,grouped).to(self.device)

    def eval(self, k, va, p, km=None, kind='CAUSAL', blend=False, integrity=None):
        base = self.base[k].base if blend and k in self.base else None
        return evaluate(p,self.y[va],integrity,self.static,SCALES if km is None else (km,),
                        self.h[va]%3==0,base,kind=='ORACLE')

    def h12(self, k, km):
        inp,y,c,tr,va,path,meta = self.fold(k,km)
        pred = lambda fn: predict(fn,va,self.device)
        p = inp.op; dev = self.device
        enc = self.model().encoder
        fit = lambda *a, **kw: learned(*a, **kw, audit=self.audit)
        start = perf_counter()
        enc_info = fit(path/'coarse.pt',enc,lambda:train(enc,tr,lambda j:(inp.encode(enc,j),None),c,ENC,.002,self.seed+301),
                       dict(**meta, job='DY-absolute', inputs='GFS causal'))
        cnn = pred(lambda j:inp.encode(enc,j))
        dest = path/'coarse-oof.npz'
        if not dest.exists() and not self.audit:
            np.savez_compressed(dest,time=self.h[va],coarse=cnn)
            write(path/'coarse-oof.json',dict(sha256=sha(dest),state_sha=enc_info['sha256'],fit_end=meta['train_end'],kind='CAUSAL'))
        oof = read(path/'coarse-oof.json')
        assert oof==dict(sha256=sha(dest),state_sha=enc_info['sha256'],fit_end=meta['train_end'],kind='CAUSAL')
        with np.load(dest,allow_pickle=False) as z:
            check_oof(z['time'],self.h[va],oof['fit_end'],z['coarse'],p.dy.shape[:1]+p.dx.shape[:1])
            np.testing.assert_allclose(cnn,z['coarse'],atol=1e-6,rtol=1e-6)
        info = dict(H2={'cnn':enc_info}, H1={}, oof=oof, dp=verify_geometry(inp,y,c,va))
        if k == 'S0':
            return info

        ids = np.arange(len(c)); j = torch.as_tensor(ids,device=dev)
        slim = lambda a: a[...,::max(1,a.shape[-2]//7),::max(1,a.shape[-1]//5)].flatten(1)
        stat_x = torch.cat((slim(inp.g), slim(inp.g-inp.g[inp.j1]), slim(inp.g-inp.g[inp.j2]),
                            inp.clock, inp.m1[:,None], inp.m2[:,None]),1).cpu().numpy()
        h2_p, h2_cost = statistical(stat_x,(c[:len(tr)]-inp.cl[inp.h[tr]]).cpu().numpy(),tr,va)
        info['H2']['statistical_cost'] = h2_cost
        cl = pred(lambda j:inp.cl[inp.h[j]])
        coarse_pred = dict(clima=cl,gfs_D=pred(lambda j:inp.g[j]+p.down(inp.cx[inp.h[j]])), cnn=cnn,
                           **{n:v+cl for n,v in h2_p.items()})
        info['H2']['results'] = {n:self.eval(k,va,p.up(torch.as_tensor(v,device=dev)).cpu().numpy(),km) for n,v in coarse_pred.items()}
        info['H2']['selection_sse'] = {n:sum(row['scales'][str(km)]['coarse']) for n,row in info['H2']['results'].items()}

        pc = pred(lambda j:p.up(c[j])); plain = pred(lambda j:p.linear(c[j])); clim = pred(lambda j:inp.fl[inp.h[j]])
        compat = pred(lambda j:p.linear(c[j])+p.up(c[j]-p.down(p.linear(c[j]))))
        baseline_detail = pc+clim
        c_anom = c-inp.cl[inp.h]
        sf = torch.cat((slim(c_anom),slim(c-c[inp.j1]),inp.clock,inp.m1[:,None]),1).cpu().numpy()
        h1_p,h1_cost = statistical(sf,(p.fine(y[:len(tr)])-inp.fl[inp.h[tr]]).cpu().numpy(),tr,va)
        h1_pred = dict(PC=pc,bilinear=plain,compatible=compat,clima=baseline_detail)
        h1_pred.update({n:baseline_detail+p.fine(torch.as_tensor(v,device=dev)).cpu().numpy() for n,v in h1_p.items()})
        info['H1']['statistical_cost'] = h1_cost
        for name, grouped in [('joint',False),('single',True)]:
            dec = self.model(grouped).decoder
            fwd = lambda j:(inp.decode(dec,j,c[j],c[inp.j1[j]],'WRF'),c[j])
            info['H1'][name] = fit(path/f'wrf-{name}.pt',dec,lambda:train(dec,tr,fwd,y,PRE,.002,self.seed+302),
                                   dict(**meta, job=f'WRF-only-{name}',inputs='WRF coarse causal'))
            h1_pred[name] = pred(lambda j:fwd(j)[0])
        info['H1']['results'] = {n:self.eval(k,va,v,km,kind='ORACLE') for n,v in h1_pred.items()}
        info['seconds'] = perf_counter()-start
        return info

    def coarse_bank(self, k, km, inp, va):
        stop = va[-1]+1
        shape = (stop,4,*inp.g.shape[-2:]); out = np.zeros(shape,dtype='float32')
        source = np.full(stop,-1,dtype='int64'); seen = {}
        for i,(name,bounds) in enumerate(BOUNDS.items()):
            a,b = np.searchsorted(self.h,[pd.Timestamp(day,tz='UTC').value//NS for day in bounds]); s = slice(a,b)
            path = self.root/name/str(km)
            proof = read(path/'coarse-oof.json'); fit = read(path/'coarse.json')
            dest = path/'coarse-oof.npz'
            assert proof['sha256']==sha(dest) and proof['state_sha']==sha(path/'coarse.pt')==fit['sha256']
            assert proof['kind']=='CAUSAL' and proof['fit_end']==fit['provenance']['train_end']==self.h[a-1]
            assert fit['provenance']['data_prefix_sha']==self.prefix and fit['provenance']['code']==self.code
            with np.load(dest,allow_pickle=False) as z:
                check_oof(z['time'],self.h[s],proof['fit_end'],z['coarse'],shape[-2:])
                assert np.all(source[s]==-1)
                out[s], source[s] = z['coarse'], i
            seen[name] = proof
            if name == k:
                break
        tr = np.flatnonzero(source[:va[0]]>=0)
        assert tr[-1]<va[0] and np.all(source[va]==i)
        return (torch.as_tensor(out,device=self.device),torch.as_tensor(source,device=self.device),tr,seen)

    def h34(self, k, km):
        inp,y,c,tr,va,path,meta = self.fold(k,km)
        oof,source,matched,seen = self.coarse_bank(k,km,inp,va)
        results = {}; jobs = {}; dev = self.device
        for name in ARMS:
            m = self.model(); pre = name not in ('A','A+','E')
            if pre:
                m.decoder.load_state_dict(torch.load(path/'wrf-joint.pt',weights_only=True,map_location=dev))
            if name == 'B': m.decoder.requires_grad_(False)
            if name == 'D':
                m.encoder.load_state_dict(torch.load(path/'coarse.pt',weights_only=True,map_location=dev))
                m.encoder.requires_grad_(False)
            rows = matched if name in ('D','C-match') else tr
            kind = name if name in ('E','F') else 'C'
            fwd = (lambda j:inp.forecast(m,j,kind,oof,source)) if name=='D' else (lambda j:inp.forecast(m,j,kind))
            history = dict(**meta, job=name, rows_sha=array_hash(self.h[rows]),
                           pretrain=sha(path/'wrf-joint.pt') if pre else None,
                           oof={n:v['sha256'] for n,v in seen.items() if n!=k} if name=='D' else None)

            def runner():
                extra = None
                if name == 'A+':
                    m.encoder.requires_grad_(False)
                    extra = train(m,tr,fwd,y,PRE,.002,self.seed+302)
                    m.encoder.requires_grad_(True)
                job = train(m,rows,fwd,y,JOINT,.001,self.seed+303,(inp.op,c) if name=='C-aux' else None)
                return dict(**job, extra_gfs=extra)

            jobs[name] = learned(path/f'{name}.pt',m,runner,history,self.audit)
            def predict_both(j):
                field, coarse = fwd(j)
                return torch.cat((field,inp.op.up(coarse)),1)

            raw = predict(predict_both,va,dev)
            pred, pc = np.split(raw,2,axis=1)
            detail_error = inp.op.down(torch.as_tensor(pred-pc,device=dev)).abs().max().item()
            if name != 'E': assert detail_error<FP32_ATOL
            results[name] = self.eval(k,va,pred,blend=True,integrity=detail_error)
            if name != 'E':
                ideal = pc+inp.op.fine(y[va]).cpu().numpy()
                climate = pc+inp.fl[inp.h[va]].cpu().numpy()
                results[f'{name}-perfect-fine'] = self.eval(k,va,ideal,km,kind='ORACLE')
                results[f'{name}-climate-fine'] = self.eval(k,va,climate,km)
            if name == 'C':
                ideal_c = predict(lambda j:inp.decode(m.decoder,j,c[j],c[inp.j1[j]],kind),va,dev)
                results['C-true-coarse'] = self.eval(k,va,ideal_c,km,kind='ORACLE')
                resume = self.model()
                resume.load_state_dict(torch.load(path/'C.pt',weights_only=True,map_location=dev))
                jj = torch.as_tensor(va[:12],device=dev)
                with torch.no_grad():
                    torch.testing.assert_close(inp.forecast(resume,jj,'C')[0], inp.forecast(m,jj,'C')[0], rtol=0,atol=0)
                    probe = self.x[:va[-1]+1].copy(); probe[va[12]:] += 9
                    state = {'cx':inp.cx.cpu().numpy(), 'cy':inp.cy.cpu().numpy()}
                    other = Inputs(probe,self.h[:len(probe)],self.static,km,state,dev)
                    torch.testing.assert_close(inp.forecast(resume,jj,'C')[0],other.forecast(resume,jj,'C')[0],rtol=0,atol=0)
            print('H3',k,name,round(results[name]['stats']['score'],6),flush=True)
        return dict(results=results,jobs=jobs,matched_hours=len(matched))

    def aggregate(self, data, keys):
        wh = []; bases = []
        for k in keys:
            a,b = [pd.Timestamp(s,tz='UTC').value//NS for s in CUTS[k]]
            t = self.h[(self.h>=a)&(self.h<b)&(self.h%3==0)]
            wh.extend(f'{k}/{int(w)}' for w in (t-a)//168)
            if k in self.base:
                x = self.base[k]; m = x.hours%3==0; np.testing.assert_array_equal(t,x.hours[m])
                bases.append(official(x.base[m],x.y[m]))
        week = np.asarray(wh)
        def row(n, blend=False):
            r = [data[k]['results'][n] for k in keys]
            return np.concatenate([z['blend']['sse_hour'] for z in r if 'blend' in z] if blend else [z['sse_hour'] for z in r])
        ref = row('A'); out = {}
        for n in data[keys[0]]['results']:
            z = row(n); out[n] = dict(kind=data[keys[0]]['results'][n]['kind'], stats=metric(z),
                                      paired_A=compare(z,ref,week),
                                      cuts={k:data[k]['results'][n]['stats']['score'] for k in keys})
            scale = lambda k: data[k]['results'][n]['scales']
            out[n]['scales'] = {km:{v:np.sum([scale(k)[km][v] for k in keys],axis=0).tolist() for v in scale(keys[0])[km]} for km in scale(keys[0])}
            if n in ARMS:
                blend = row(n,True); control = np.concatenate(bases); tail = week[-len(control):]
                out[n].update(blend=metric(blend), blend_vs_r28=compare(blend,control,tail),
                              versus_r28=compare(z[-len(control):],control,tail))
                if n != 'E':
                    clim, ideal = map(lambda v:metric(row(n+v))['score'],('-climate-fine','-perfect-fine'))
                    out[n]['fine_oracle_fraction'] = (metric(z)['score']-clim)/(ideal-clim) if ideal>clim else None
        out['comparisons'] = {f'{n}-{a}':compare(row(n),row(a),week) for n,a in
                              [('C','A+'),('C','A'),('D','C-match'),('C-aux','C'),('F','C'),('B','C'),('E','A')]}
        den = out['A-perfect-fine']['paired_A']['delta']
        out['comparisons']['C-A']['fraction_A_perfect_fine'] = out['C']['paired_A']['delta']/den if den>0 else None
        return out


def snapshot(path, row, audit):
    if audit:
        numeric_equal(json.loads(json.dumps(row)), read(path))
    else:
        write(path,row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--audit',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tick = perf_counter()
    with (gpu_lock() if args.device=='cuda' else nullcontext(0.)) as waited:
        c = Campaign(args); h12 = {}; h34 = {}
        for k in ('S0',*EARLY):
            h12[k] = {str(km):c.h12(k,km) for km in SCALES}
            print('H1/H2',k,'complete',flush=True)
        sel = {str(km):sum(h12[k][str(km)]['H2']['selection_sse']['cnn'] for k in EARLY) for km in SCALES}
        km = int(min(sel,key=sel.get))
        snapshot(c.root/'selection.json',dict(cuts=list(EARLY), cnn_coarse_sse=sel, km=km),args.audit)
        print('Scale selected',km,sel,flush=True)
        h12_stable = lambda: {k:{a:{n:v for n,v in p.items() if n!='seconds'} for a,p in r.items()} for k,r in h12.items()}
        def scientific_h12():
            rows = h12_stable()
            for r in rows.values():
                for p in r.values():
                    for k in ('H1','H2'): p[k] = {n:v for n,v in p[k].items() if n!='statistical_cost'}
            return rows
        if not args.audit:
            write(c.root/'h12-early.json',h12)
        for k in EARLY: h34[k] = c.h34(k,km)
        early = c.aggregate(h34,EARLY)
        prim = early['comparisons']['C-A']; extra = early['comparisons']['C-A+']
        gate = prim['delta']>.001 and extra['delta']>.001 and prim['worst_exclusion']>0 and sum(v>0 for v in prim['weeks'].values())>=4 and all(early['C']['cuts'][k]>early['A']['cuts'][k] for k in EARLY)
        snapshot(c.root/'early.json',dict(summary=early, expansion=gate),args.audit)
        print('Early transfer gate',gate, 'C−A',prim['delta'],'C−A+',extra['delta'],flush=True)
        for k in DEV:
            h12[k] = {str(a):c.h12(k,a) for a in SCALES}
            print('H1/H2',k,'complete',flush=True)
            h34[k] = c.h34(k,km)
        out = dict(scale=km, early=early, historical=c.aggregate(h34,DEV), expansion=gate,
                   h12=scientific_h12(), h34=h34, prefix_sha=c.prefix, r28_sha=c.control_sha, code=c.code)
        snapshot(c.root/'result.json',out,args.audit)
        if not args.audit:
            write(c.root/'cost.json',dict(seconds=perf_counter()-tick,wait_seconds=waited,rss_mib=peak_mib(),
                                          statistics={k:{a:{j:p[j].get('statistical_cost') for j in ('H1','H2')} for a,p in r.items()} for k,r in h12.items()}))
    print('R29 complete',args.audit,flush=True)


if __name__ == '__main__': main()
