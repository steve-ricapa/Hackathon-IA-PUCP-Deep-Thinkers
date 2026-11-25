"""Capacity-matched local, regional, and FiLM-conditioned decoders."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train.agent_a.round2.models import terrain
from train.shared.geo import starter_grid


class RegionalCNN(nn.Module):
    def __init__(self, static, kind, seasonal=False):
        super().__init__()
        width = {'LOCAL':48, 'GLOBAL':48, 'HYBRID':44,
                 'GLOBAL-MATCHED':38,'HYBRID-MATCHED':39}[kind]
        kind=kind.removesuffix('-MATCHED')
        self.kind, self.seasonal = kind, seasonal
        self.register_buffer('grid', torch.from_numpy(starter_grid(static)), persistent=False)
        z=static['dem']; maps=np.stack((z,*terrain(static)))
        maps=(maps-maps.mean((1,2),keepdims=True))/maps.std((1,2),keepdims=True).clip(1e-8)
        self.register_buffer('terrain',torch.from_numpy(maps[None].astype('float32')),persistent=False)
        self.location=nn.Parameter(torch.zeros(1,4,70,35))
        if kind!='GLOBAL':
            self.local=nn.Sequential(nn.Conv2d(17,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),nn.GELU())
        if kind!='LOCAL':
            yy,xx=torch.meshgrid(torch.linspace(1,-1,17),torch.linspace(-1,1,13),indexing='ij')
            self.register_buffer('coords',torch.stack((yy,xx))[None],persistent=False)
            self.reg=nn.Sequential(nn.Conv2d(19,24,3,padding=1),nn.GELU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.GELU())
            # 3x3 ordered sectors cover the entire grid rather than erasing position with one mean.
            self.summary=nn.Sequential(nn.Linear(32*9,32),nn.GELU(),nn.Linear(32,2*width))
        if kind=='GLOBAL':
            self.lift=nn.Sequential(nn.Conv2d(32,width,3,padding=1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),nn.GELU())
        self.dec=nn.Sequential(nn.Conv2d(width+8+2*int(seasonal),width,3,padding=1),nn.GELU(),
                               nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,4,1))

    def forward(self,x,h,missing):
        # h is UTC hour, or [UTC hour, sin(day-of-year), cos(day-of-year)] for DATE.
        b=len(x); hour=h[:,0] if h.ndim==2 else h; angle=hour.float()*torch.pi/12
        meta=torch.cat((angle.sin()[:,None],angle.cos()[:,None],missing.float()),1)
        g=torch.cat((x.permute(0,1,4,2,3).reshape(b,12,17,13),meta[:,:,None,None].expand(-1,-1,17,13)),1)
        f=self.local(g) if self.kind!='GLOBAL' else None
        if self.kind!='LOCAL':
            r=self.reg(torch.cat((g,self.coords.expand(b,-1,-1,-1)),1)); a,o=self.summary(F.adaptive_avg_pool2d(r,(3,3)).flatten(1)).chunk(2,1)
            if self.kind=='GLOBAL':
                f=self.lift(F.interpolate(r,(17,13),mode='bilinear',align_corners=True))
            f=f*(1+.25*a.tanh()[:,:,None,None])+o[:,:,None,None]
        out=F.grid_sample(f,self.grid.expand(b,-1,-1,-1),align_corners=True)
        features=[out,self.terrain.expand(b,-1,-1,-1),self.location.expand(b,-1,-1,-1)]
        if self.seasonal: features.append(h[:,1:,None,None].expand(-1,-1,70,35))
        return self.dec(torch.cat(features,1)).permute(0,2,3,1)
