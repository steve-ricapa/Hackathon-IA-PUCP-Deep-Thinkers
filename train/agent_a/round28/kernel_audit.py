"""Re-fit R12/R14/R17 local kernels with the frozen recipe and attest cached deltas."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from train.agent_a.round10.detail import inputs, pcs
from train.agent_a.round10.local_kernels import normalize, regions, ridge
from train.agent_a.round10.mkl import Fold, geometry, gram
from train.agent_a.round10.pls import coordinates
from train.agent_a.round12.run import alpha, localized, temporal_gram, trajectory
from train.agent_a.round14.views import Views
from train.agent_a.round15.model import pcs as privileged_pcs
from train.agent_a.round17.model import descriptors, metric
from train.agent_a.round9.data import spacing
from train.agent_a.round27.baseline import CUTS, load_prefix
from train.agent_a.round27.evaluate import numeric_equal
from train.shared.data import Dataset, split_indices
from train.shared.preprocess import temporal_windows
from .baseline import KEYS, ROOT, read, sha, write, read_field


def wind(d,f,geom,tr,va,k):
    v=Views(d); g,z,_=f.policy('inner',alpha(k,False)); f.full.clear()
    w,m=temporal_windows(d.x,d.times); x=w[:,-1]; trend=(x-w[:,-3])*(~m[:,0,None,None,None]); raw=np.concatenate((x,np.gradient(x,axis=2),np.gradient(x,axis=1),trend),-1).reshape(len(x),-1,16)
    x=x.reshape(len(x),-1,4); h=v.h; yp=descriptors(d.y[tr],d.static)[0]; zp,_=privileged_pcs(yp,yp[:1],12)
    out=[np.zeros((len(va),2450,2)) for _ in range(3)]; y=f.y.reshape(len(tr),2450,2)
    for weight,sel in regions(d.static,8):
        pix=np.flatnonzero(weight>.035); ww=weight[pix]; yy=y[:,pix]; tgt=yy.reshape(len(tr),-1); a=raw[:,sel].reshape(len(x),-1).astype('float64'); mu=a[tr].mean(0); sd=a[tr].std(0).clip(.05)
        a,b=pcs((a[tr]-mu)/sd,(a[va]-mu)/sd,64); s=a.std(0).clip(.01)
        a,b,_=coordinates(a/s,b/s,(yy*np.sqrt(ww)[None,:,None]).reshape(len(tr),-1),32); s=a.std(0).clip(.01); a,b=a/s,b/s
        s,t=normalize(g,*gram(a,b,f.t,f.u)); j,k0=temporal_gram(f,trajectory(x[:,sel],h,6)['trend'],g)
        px=pix[np.argsort(-ww,kind='stable')[::max(1,len(pix)//24)][:24]]; H,J=temporal_gram(f,v.wind_views(px,{'slope'})['slope'],g)
        L=np.linalg.cholesky(metric(a,zp)); G,V=normalize(g,*gram(a@L,b@L,f.t,f.u)); rt=.375*(g+s)+.25*j; rv=.375*(z+t)+.25*k0
        pairs=[(.5*(g+s),.5*(z+t)),(rt,rv),(rt+.25*(H-s),rv+.25*(J-t)),(rt+.25*(H-s)+.125*(G-s),rv+.25*(J-t)+.125*(V-t))]
        preds=[ridge(p,q,1.)@tgt for p,q in pairs]
        for i,c in enumerate(out): c[:,pix]+=.25*ww[None,:,None]*(preds[i+1]-preds[i]).reshape(len(va),len(pix),2)
    return [a.reshape(len(va),70,35,2) for a in out]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',action='store_true'); a=p.parse_args(); tick=perf_counter(); d=load_prefix(); rows={}; record=ROOT/'kernel-refits.json'; srcs=read(ROOT/'base.json')['source']
    for k in KEYS:
        tr,va=split_indices(d.times,*CUTS[k]); stop=va[-1]+1; dd=Dataset(d.x[:stop],d.y[:stop],d.times[:stop],d.static); f=(dd.times[va],None,None,dd.static,CUTS[k]); ds=spacing(dd.static)
        feat,_=geometry(dd); fd=Fold(dd,feat,tr,va,ds); w=wind(dd,fd,feat,tr,va,k); del fd
        rt={**feat,'pls':inputs(dd,*temporal_windows(dd.x,dd.times))['interior-grad']}; fd=Fold(dd,rt,tr,va,ds,True); g,z,_=fd.policy('inner',alpha(k,True)); fd.full.clear()
        thermo=.25*localized(fd,dd,g,z,12,True); src=srcs[k]['r10_anchors']; raw=[thermo,*w]; names=('r12-thermo','r12-wind','r14','r17'); saved=[read_field(r['artifact'],f,'delta') for r in src['r12']]+[read_field(src['r14']['artifact'],f,src['r14']['selected']),read_field(src['r17'][1],f,'privileged')]
        err={n:float(np.max(abs(x-y))) for n,x,y in zip(names,raw,saved)}; print('kernel refit',k,err,flush=True)
        for x,y in zip(raw,saved): np.testing.assert_allclose(x,y,rtol=5e-5,atol=2e-6)
        rows[k]=dict(train=[str(d.times[tr[0]]),str(d.times[tr[-1]])],hours=len(tr),errors=err)
    if a.audit: numeric_equal(rows,read(record)['folds'])
    else: write(record,dict(folds=rows,seconds=perf_counter()-tick,base_sha256=sha(ROOT/'base.json'),cpu=True))


if __name__=='__main__': main()
