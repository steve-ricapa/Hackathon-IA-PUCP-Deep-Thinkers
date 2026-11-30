"""Local rectilinear metric projection; no wrap or component rotations."""
import numpy as np


def axes(static):
    lat,lon=(np.asarray(static[k],dtype='float64') for k in ('wrf_lats','wrf_lons'))
    y=(lat-lat.mean())*111.195; x=(lon-lon.mean())*(111.195*np.cos(np.deg2rad(lat.mean())))
    assert (np.diff(x)>0).all() and (np.diff(y)>0).all()
    return x,y


def mesh(x,y):
    return np.stack(np.meshgrid(x,y),-1)


def indices(a,pos):
    j=np.searchsorted(a,pos,side='right').clip(1,len(a)-1)-1
    inv=1/(a[j+1]-a[j]); frac=((pos-a[j])*inv).clip(0,1)
    return j,frac,inv*((pos>=a[0])&(pos<=a[-1]))


def sample(f,x,y,pos,gradient=False):
    j,u,dx=indices(x,pos[...,0]); i,v,dy=indices(y,pos[...,1]); u=u[...,None]; v=v[...,None]
    a,b,c,d=f[i,j],f[i,j+1],f[i+1,j],f[i+1,j+1]
    out=(1-v)*((1-u)*a+u*b)+v*((1-u)*c+u*d)
    if not gradient: return out
    jac=np.stack((((1-v)*(b-a)+v*(d-c))*dx[...,None],((1-u)*(c-a)+u*(d-b))*dy[...,None]),-1)
    return out,jac


def torch_warp(field,x,y,query):
    """PyTorch counterpart with piecewise km→index conversion, align_corners=True."""
    import torch
    from torch.nn.functional import grid_sample
    def norm(a,v):
        a=torch.as_tensor(a,dtype=v.dtype,device=v.device)
        i=torch.searchsorted(a,v.contiguous(),right=True).clamp(1,len(a)-1)-1
        return 2*(i+(v-a[i])/(a[i+1]-a[i]))/(len(a)-1)-1
    grid=torch.stack((norm(x,query[...,0]),norm(y,query[...,1])),-1)[None]
    return grid_sample(field.permute(2,0,1)[None],grid,padding_mode='border',align_corners=True)[0].permute(1,2,0)
