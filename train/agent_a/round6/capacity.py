"""Follow-up ablation: match parameter budgets within 3% without changing the decoder inputs."""
import pandas as pd
import torch

from train.shared.data import load_dataset, Dataset
from .run import A, trial, contract, write


def main():
    torch.set_num_threads(2)
    _,lock,cuts=contract(); d=load_dataset()
    n=d.times.searchsorted(pd.Timestamp(cuts['C3'][0],tz='UTC'))
    d=Dataset(d.x[:n],d.y[:n],d.times[:n],d.static)
    out={}
    for k in ('GLOBAL-MATCHED','HYBRID-MATCHED'):
        out[k]=trial(d,cuts,k,k,'uniform',lock)
        write(A/'capacity.json',out)


if __name__=='__main__': main()
