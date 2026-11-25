"""Low-mode spectral residual on GFS; geographic interpolation stays unchanged."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from train.shared.starter import StarterCNN


class FourierResidual(nn.Module):
    def __init__(self, width, rank=12, modes=5, pad=3):
        super().__init__()
        self.modes,self.pad=modes,pad
        self.lift=nn.Conv2d(16,rank,1)
        self.weight=nn.Parameter(torch.randn(2,rank,modes,modes,2)*.12)
        self.out=nn.Conv2d(rank,width,1,bias=False)
        nn.init.normal_(self.out.weight,std=.02)
        y,x=torch.meshgrid(torch.linspace(1,-1,17),torch.linspace(-1,1,13),indexing='ij')
        self.register_buffer('coord',torch.stack((y,x))[None],persistent=False)

    def forward(self,x):
        p,k=self.pad,self.modes
        x=F.gelu(self.lift(torch.cat((x,self.coord.expand(len(x),-1,-1,-1)),1)))
        x=F.pad(x,(p,p,p,p),mode='reflect')
        z=torch.fft.rfft2(x,norm='ortho'); w=torch.view_as_complex(self.weight)
        r=torch.zeros_like(z)
        r[:,:,:k,:k]=z[:,:,:k,:k]*w[0]
        r[:,:,-k:,:k]=z[:,:,-k:,:k]*w[1]
        q=torch.fft.irfft2(r,s=x.shape[-2:],norm='ortho')[:,:,p:-p,p:-p]
        return self.out(F.gelu(q))


class Model(StarterCNN):
    def __init__(self,static,arm):
        super().__init__(static,w=48)
        self.fourier=FourierResidual(48) if arm!='CNN' else None
        self.refine=None
        if arm in ('REFINE','HOURS'):
            self.refine=nn.Sequential(nn.Conv2d(9,12,3,padding=1),nn.GELU(),
                                      nn.Conv2d(12,12,3,padding=1,groups=12),nn.GELU(),nn.Conv2d(12,4,1))
            nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward(self,x,h,missing):
        if self.fourier is None: return super().forward(x,h,missing)
        b=len(x); a=h.float()*(2*math.pi/24)
        hh=torch.stack((a.sin(),a.cos()),1)[...,None,None].expand(-1,-1,17,13)
        x=x.permute(0,1,4,2,3).reshape(b,12,17,13); g=torch.cat((x,hh),1)
        grid=self.grid.expand(b,-1,-1,-1); dem=self.dem.expand(b,-1,-1,-1)
        z=F.grid_sample(self.enc(g)+self.fourier(g),grid,align_corners=True)
        p=self.dec(torch.cat((z,dem,self.static.expand(b,-1,-1,-1)),1))
        if self.refine is not None:
            raw=F.grid_sample(x[:,-4:],grid,align_corners=True)
            p=p+self.refine(torch.cat((p,raw,dem),1))
        return p.permute(0,2,3,1)
