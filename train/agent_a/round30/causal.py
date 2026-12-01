"""Matched causal 2x2; targets may be later than origin, GFS never is."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from train.agent_a.gpu import gpu_lock
from train.agent_a.round27.baseline import CUTS, DEV, NS, S, array_hash, load_prefix, read, sha, write
from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.evaluate import numeric_equal
from train.agent_a.round28.baseline import ROOT as R28, baseline
from train.agent_a.round29.evaluate import compare, metric, official
from train.agent_a.round29.fit import learned
from train.agent_a.round29.model import hourly, nchw
from train.shared.geo import bilinear, starter_grid

EARLY = tuple(CUTS)[:3]
LAGS = (0,-1,-2,-3,-6,-12,-24)
LEADS = (0,1,2)
CELLS = ('SR','SF','LR','LF')
MODES = ('direct','joint','aggregate')
ROOT = Path('.private/experiments/round30-causal')
SEED, EPOCHS, BATCH = 30, 12, 32


def neighbors(hours, offsets):
    if not len(hours) or np.any(np.diff(hours)<=0): raise ValueError('Nonmonotonic hours')
    t = hours[:,None]+offsets; j = np.searchsorted(hours,t).clip(0,len(hours)-1)
    return np.where(hours[j]==t,j,-1)


def crop_mask(s):
    def axis(native, fine):
        z = np.sort(native); j = np.searchsorted(z,fine,side='right').clip(1,len(z)-1)-1
        return np.isin(native,z[np.unique(np.r_[j,j+1])])
    return axis(s['gfs_lats'],s['wrf_lats'])[:,None]&axis(s['gfs_lons'],s['wrf_lons'])[None,:]


def make_windows(z, hours, cell, spatial):
    if cell not in CELLS: raise ValueError(cell)
    i = neighbors(hours,LAGS); m = i>=0
    if cell.startswith('S'): m[:,3:] = False
    space = spatial if cell.endswith('R') else np.ones_like(spatial)
    mask = m[:,:,None,None]&space[None,None]
    v = np.where(mask[:,:,:, :,None],z[i.clip(0)],0.)
    out = np.concatenate((v,mask[...,None]),axis=-1)
    return np.ascontiguousarray(out.transpose(0,1,4,2,3).reshape(len(z),35,*spatial.shape),dtype='float32')


def fold_indices(h,start,end):
    a,b = np.searchsorted(h,[start,end]); n = np.searchsorted(h,start-24)
    labels = neighbors(h[:b],LEADS); rows = np.flatnonzero(((labels>=0)&(labels<n)).all(1))
    assert len(rows) and h[labels[rows].max()]<start-24
    return rows,np.arange(a,b),n,labels


def aggregate(h, forecasts, targets):
    src = neighbors(h,(0,-1,-2))[targets]; keep = src>=0
    wt = keep*np.array([.65,.23,.12]); wt /= wt.sum(1,keepdims=True)
    aligned = forecasts[src.clip(0),np.arange(3)]
    return np.einsum('nh,nh...->n...',wt,aligned),aligned,keep


def conv(a,b,ks=3): return nn.Sequential(nn.Conv2d(a,b,ks,padding=ks//2),nn.GELU())


class Net(nn.Module):
    def __init__(self,s):
        super().__init__()
        self.register_buffer('grid',torch.tensor(starter_grid(s),dtype=torch.float32),persistent=False)
        lat,lon = np.meshgrid(s['wrf_lats'],s['wrf_lons'],indexing='ij')
        top = np.stack((s['dem'],lat,lon)); top = (top-top.mean((1,2),keepdims=True))/top.std((1,2),keepdims=True).clip(1e-6)
        self.register_buffer('top',torch.tensor(top,dtype=torch.float32)[None],persistent=False)
        self.enc = conv(35,16); self.deep = nn.Sequential(conv(16,24),conv(24,24)); self.merge = conv(64,16,1)
        self.fine = conv(19,12,1); self.head = nn.Sequential(conv(15,12,1),nn.Conv2d(12,4,1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,h):
        low = self.enc(x); deep = self.deep(F.avg_pool2d(low,2,ceil_mode=True))
        u = F.interpolate(deep,size=low.shape[-2:],mode='bilinear',align_corners=False)
        z = self.merge(torch.cat((low,u,deep.mean((2,3),keepdim=True).expand_as(u)),1))
        a = F.grid_sample(z,self.grid.expand(len(x),-1,-1,-1),align_corners=True)
        q = self.fine(torch.cat((a,self.top.expand(len(x),-1,-1,-1)),1))
        lead = torch.arange(3,device=x.device); angle = (h[:,None]+lead)*(torch.pi/12)
        clock = torch.stack((angle.sin(),angle.cos(),lead[None].expand_as(angle)/2.),2)
        f = torch.cat((q[:,None].expand(-1,3,-1,-1,-1),clock[...,None,None].expand(-1,-1,-1,*q.shape[-2:])),2)
        return self.head(f.flatten(0,1)).reshape(len(x),3,4,*q.shape[-2:])


def batches(i): return np.array_split(i,np.arange(BATCH,len(i),BATCH))


def train(net,tr,forward,y,labels,weights):
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    rng = np.random.default_rng(SEED); losses = []
    for _ in range(EPOCHS):
        total = torch.zeros((),device=y.device)
        for j in batches(rng.permutation(tr)):
            opt.zero_grad(set_to_none=True)
            err = forward(net,j)-y[labels[j]]
            loss = (err.square().mean((0,2,3,4))*weights).sum()/weights.sum()
            loss.backward(); opt.step(); total += loss.detach()*len(j)
        losses.append(total.item()/len(tr))
    if not np.isfinite(losses).all(): raise ValueError('Nonfinite loss')
    return dict(epochs=EPOCHS,rows=len(tr),updates=EPOCHS*len(batches(tr)),loss=losses)


def eval_fold(d,k,base,root,args):
    h = d.times.asi8//NS; start,end = [pd.Timestamp(s,tz='UTC').value//NS for s in CUTS[k]]
    tr,va,n,labels = fold_indices(h,start,end); stop = va[-1]+1
    h = h[:stop]; s = d.static; x = d.x[:stop]; raw_y = d.y[:stop]
    z = (x-x[:n].mean(0,dtype='float64'))/x[:n].std(0,dtype='float64').clip(.02)
    aligned = bilinear(x,s)/S; y = raw_y/S
    # Anomaly is from the origin. Calendar correction refers to the target lead.
    cx = hourly(aligned,h%24,n); cy = hourly(y,h%24,n)
    T = lambda a: torch.as_tensor(a,device=args.device)
    g = T(nchw(aligned-cx[h%24])); cl = T(nchw(cy)); hour = T(h%24); Y = T(nchw(y)); lead = T(np.array(LEADS))
    valid = va[h[va]%3==0]; origins = np.arange(max(0,va[0]-2),stop)
    old = neighbors(h,(0,-1,-2))[valid]; all_leads = (old>=0).all(1)
    assert np.isin(old[old>=0],origins).all()
    b = base[k].base if k in base else None
    if b is not None: np.testing.assert_array_equal(base[k].hours,h[va])
    rows = {}; jobs = {}
    final = lambda q: np.moveaxis(q,1,-1)*S
    zmask = crop_mask(s)
    for cell in CELLS:
        X = T(make_windows(z,h,cell,zmask))
        def forward(m,j): return m(X[j],hour[j])+g[j,None]+cl[(hour[j,None]+lead)%24]
        for mode in MODES[:2]:
            torch.manual_seed(SEED); m = Net(s).to(args.device); w = T(np.array([1,0,0] if mode=='direct' else [1,.5,.5],dtype='float32'))
            meta = dict(cut=k,cell=cell,mode=mode,device=args.device,seed=SEED,code=sha(Path(__file__)),
                        rows_sha=array_hash(h[tr],h[labels[tr]]),norm_end=int(h[n-1]),data=args.data)
            tag = f'{cell}-{mode}'
            jobs[tag] = learned(root/k/f'{tag}.pt',m,lambda:train(m,tr,forward,Y,labels,w),meta,args.audit)
            with torch.no_grad():
                f = np.concatenate([forward(m,j).cpu().numpy() for j in batches(origins)])
                if cell=='LF' and mode=='joint':
                    t = int(va[0]); zz = z.copy(); zz[t+1:] += 99
                    perturbed = T(make_windows(zz,h,cell,zmask))
                    torch.testing.assert_close(m(X[t:t+1],hour[t:t+1]),m(perturbed[t:t+1],hour[t:t+1]),rtol=0,atol=0)
            agg,leads,_ = aggregate(h[origins],f,valid-origins[0]); p = final(leads[:,0])
            def score(q):
                a = dict(sse=official(q,raw_y[valid]).tolist())
                if b is not None: a['blend'] = official(.75*b[valid-va[0]]+.25*q,raw_y[valid]).tolist()
                return a
            rows[tag] = score(p)
            if mode=='joint':
                rows[tag]['leads'] = [official(final(leads[all_leads,l]),raw_y[valid[all_leads]]).tolist() for l in LEADS]
                rows[f'{cell}-aggregate'] = score(final(agg))
        print(k,cell,[round(metric(np.asarray(rows[f'{cell}-{m}']['sse']))['score'],6) for m in MODES],flush=True)
    return dict(rows=rows,jobs=jobs,n=len(tr),hours=h[valid].tolist(),common_leads=int(all_leads.sum()),
                base=official(b[valid-va[0]],raw_y[valid]).tolist() if b is not None else None)


def summary(rows,keys):
    tags = rows[keys[0]]['rows']; ref = 'SR-direct'
    sse = lambda tag, field='sse': np.concatenate([rows[k]['rows'][tag][field] for k in keys if field in rows[k]['rows'][tag]])
    weeks = np.concatenate([[f'{k}/{(h-pd.Timestamp(CUTS[k][0],tz="UTC").value//NS)//168}' for h in rows[k]['hours']] for k in keys])
    base = np.concatenate([rows[k]['base'] for k in keys if rows[k]['base'] is not None]); wbase = weeks[-len(base):]
    out = {}; p0 = sse(ref)
    for tag in tags:
        p = sse(tag); blend = sse(tag,'blend')
        out[tag] = dict(stats=metric(p),paired=compare(p,p0,weeks),blend=metric(blend),
                        blend_paired=compare(blend,base,wbase),vs_r28=compare(p[-len(base):],base,wbase))
        if 'leads' in rows[keys[0]]['rows'][tag]:
            out[tag]['leads'] = [metric(np.concatenate([rows[k]['rows'][tag]['leads'][l] for k in keys])) for l in LEADS]
    effects = {}
    for m in MODES:
        a,b,c,d = (out[f'{tag}-{m}']['stats']['score'] for tag in CELLS)
        effects[m] = dict(history=((c-a)+(d-b))/2, space=((b-a)+(d-c))/2, interaction=d-c-b+a)
    return dict(base=metric(base),models=out,effects=effects)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--audit',action='store_true'); args = p.parse_args()
    torch.set_num_threads(3); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    tick = perf_counter(); root = ROOT/args.device
    with (gpu_lock() if args.device=='cuda' else nullcontext()):
        d = load_prefix(); base,_ = baseline(d); args.data=array_hash(d.x,d.y,d.times.asi8,*(d.static[k] for k in sorted(d.static)))
        folds = {}; data = {}
        for stage,keys in [('early',EARLY),('historical',DEV)]:
            for k in keys: folds[k] = eval_fold(d,k,base,root,args)
            data[stage] = summary(folds,keys)
            if stage=='early':
                sel = max(data[stage]['models'],key=lambda tag:data[stage]['models'][tag]['stats']['score'])
                a = data[stage]['models'][sel]; dp=a['paired']; gate = dp['delta']>.001 and a['blend_paired']['delta']>.001 and sum(v>0 for v in dp['weeks'].values())>=4 and dp['worst_exclusion']>0
                print('Frozen',sel,'gate',gate,flush=True)
                if args.audit: numeric_equal({'selected':sel,'gate':gate},read(root/'selection.json'))
                else: write(root/'selection.json',dict(selected=sel,gate=gate))
        data.update(folds=folds,selected=sel,gate=gate,r28_sha=sha(R28/'base.json'))
        path = root/'result.json'
        if args.audit: numeric_equal(json.loads(json.dumps(data)),read(path))
        else:
            write(path,data); write(root/'cost.json',dict(seconds=perf_counter()-tick,rss_mib=peak_mib()))
    print('R30 complete',args.audit,flush=True)


if __name__=='__main__': main()
