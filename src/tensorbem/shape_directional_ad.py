"""Matched shape directional derivatives of the Rankine added-mass functional.

Opt-in Torch FP64 reference for the existing shape_gradient quadrature operator.
Fixed triangular topology, translation modes, deeply submerged closed body.
Not a free-surface derivative or a full vertex-gradient implementation.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.func import jvp

from .geometry3d import TriangleMesh
from .shape_gradient import line_rule, unit_triangle_rule


def _rules(v, order):
    xi, eta, w = unit_triangle_rule(order)
    t, wt = line_rule(order)
    return tuple(v.new_tensor(np.array(x, copy=True)) for x in
                 (np.stack((1-xi-eta, xi, eta), axis=1), w, t, wt))


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _geometry(v, f, shape, direction=None):
    a = v[f]
    e, g = a[:, 1]-a[:, 0], a[:, 2]-a[:, 0]
    cross = torch.linalg.cross(e, g)
    size = _norm(cross)
    normal = cross/size[:, None]
    center = a.mean(1)
    points = torch.einsum('qk,pkd->pqd', shape, a)
    if direction is None:
        return a, size, normal, center, points
    da = direction[f]
    dcross = (torch.linalg.cross(da[:, 1]-da[:, 0], g)
              + torch.linalg.cross(e, da[:, 2]-da[:, 0]))
    ds = (normal*dcross).sum(-1)
    dn = (dcross-normal*ds[:, None])/size[:, None]
    return (a, size, normal, center, points), (da, ds, dn, da.mean(1), torch.einsum('qk,pkd->pqd', shape, da))


def _self(a, t, wt, da=None):
    # Centroid-to-edge Duffy sectors; radial singularity cancels exactly.
    x = a[:, [1, 2, 0]]-a.mean(1)[:, None]
    y = a[:, [2, 0, 1]]-a.mean(1)[:, None]
    cross = torch.linalg.cross(x, y)
    size = _norm(cross)
    r = (1-t)[None, None, :, None]*x[:, :, None]+t[None, None, :, None]*y[:, :, None]
    length = _norm(r)
    integral = (wt/length).sum(-1)
    val = (size*integral).sum(1)/(4*math.pi)
    if da is None:
        return val
    dx = da[:, [1, 2, 0]]-da.mean(1)[:, None]
    dy = da[:, [2, 0, 1]]-da.mean(1)[:, None]
    dc = torch.linalg.cross(dx,y)+torch.linalg.cross(x,dy)
    ds = (cross*dc).sum(-1)/size
    dr = (1-t)[None,None,:,None]*dx[:,:,None]+t[None,None,:,None]*dy[:,:,None]
    di = (-wt*(r*dr).sum(-1)/length.pow(3)).sum(-1)
    return val, (ds*integral+size*di).sum(1)/(4*math.pi)


def _operators(v, f, rules, block_rows, direction=None):
    shape,w,t,wt=rules
    geo=_geometry(v,f,shape,direction)
    if direction is None:
        a,size,n,c,p=geo; ss=_self(a,t,wt)
    else:
        (a,size,n,c,p),(da,ds,dn,dc,dp)=geo
        ss,dss=_self(a,t,wt,da)
    S=[]; D=[]; dS=[]; dD=[]
    panels=len(f); ids=torch.arange(panels,device=v.device)
    # Existing quadrature sign: D = +n_j dot (x_i-y)/(4 pi r^3).
    w=w/(4*math.pi)
    for start in range(0,panels,block_rows):
        end=min(start+block_rows,panels)
        diag=ids[start:end,None]==ids[None,:]
        r=c[start:end,None,None,:]-p[None]
        # Never evaluate a singular self distance in the off-diagonal graph.
        r=torch.where(diag[:,:,None,None],torch.ones_like(r),r)
        inv=1/_norm(r); dot=(r*n[None,:,None,:]).sum(-1)
        s0=(w*inv).sum(-1); d0=(w*dot*inv.pow(3)).sum(-1)
        S.append(torch.where(diag,ss[None],size[None]*s0))
        D.append(torch.where(diag,0.,size[None]*d0))
        if direction is not None:
            dr=dc[start:end,None,None,:]-dp[None]
            dr=torch.where(diag[:,:,None,None],0.,dr)
            radial=(r*dr).sum(-1)
            ddot=(r*dn[None,:,None,:]+dr*n[None,:,None,:]).sum(-1)
            ds0=(-w*radial*inv.pow(3)).sum(-1)
            dd0=(w*(ddot*inv.pow(3)-3*dot*radial*inv.pow(5))).sum(-1)
            dS.append(torch.where(diag,dss[None],ds[None]*s0+size[None]*ds0))
            dD.append(torch.where(diag,0.,ds[None]*d0+size[None]*dd0))
    out=(torch.cat(S),torch.cat(D),n,size/2)
    if direction is None:
        return out
    return out,(torch.cat(dS),torch.cat(dD),dn,ds/2)


def _value(v,f,rules,block_rows,mode,density):
    S,D,n,area=_operators(v,f,rules,block_rows)
    m=n[:,mode]; M=.5*torch.eye(len(f),dtype=v.dtype,device=v.device)-D
    phi=torch.linalg.solve(M,-S@m)
    return (-density*m*area)@phi


def _analytic(v,direction,f,rules,block_rows,mode,density):
    (S,D,n,area),(dS,dD,dn,darea)=_operators(v,f,rules,block_rows,direction)
    m=n[:,mode]; dm=dn[:,mode]
    M=.5*torch.eye(len(f),dtype=v.dtype,device=v.device)-D
    phi=torch.linalg.solve(M,-S@m)
    w=-density*m*area; dw=-density*(dm*area+m*darea)
    dphi=torch.linalg.solve(M,-dS@m-S@dm+dD@phi)
    return w@phi,dw@phi+w@dphi


def added_mass_directional(mesh: TriangleMesh, direction, *, dof=0, density=1.,
                           quadrature_order=8, backend='analytic', fd_step=1e-5,
                           block_rows=16, device='cpu'):
    """Return (added mass, directional derivative) for vertices + t*direction.

    Analytic manually differentiates metrics, quadrature and the linear solve;
    AD uses forward-mode JVP of the same Torch value operator; FD uses two
    perturbed solves in addition to the unperturbed value. No network training.
    Valid closed nondegenerate mesh, no remeshing or intersections. FD perturbation
    step is in the parameter t. The baseline is the quadrature transcription,
    not the production exact-solid-angle operator. Device support is unqualified
    except for CPU; caller must run accelerator compatibility tests separately.
    """
    if not isinstance(mesh,TriangleMesh): raise TypeError('mesh must be TriangleMesh')
    if type(dof) is not int or not 0<=dof<=2 or not math.isfinite(density) or density<=0:
        raise ValueError('translation mode 0..2 and positive density required')
    if type(block_rows) is not int or block_rows<1:
        raise ValueError('positive block_rows required')
    if backend not in ('analytic','fd','ad'):
        raise ValueError('unknown derivative backend')
    v=torch.tensor(mesh.vertices,dtype=torch.float64,device=device)
    f=torch.tensor(mesh.faces,dtype=torch.long,device=device)
    d=torch.as_tensor(direction,dtype=v.dtype,device=v.device).detach()
    if d.shape!=v.shape or not bool(torch.isfinite(d).all()):
        raise ValueError('finite vertex direction with shape (V,3) required')
    rules=_rules(v,quadrature_order)
    def value(x): return _value(x,f,rules,block_rows,dof,density)
    if backend=='analytic':
        result=_analytic(v,d,f,rules,block_rows,dof,density)
    elif backend=='ad':
        result=jvp(value,(v,),(d,))
    else:
        if not math.isfinite(fd_step) or fd_step<=0: raise ValueError('positive finite FD step required')
        # Existing geometry validator rejects degenerate/open/reversed perturbations.
        for sign in (-1,1): TriangleMesh((v+sign*fd_step*d).cpu().numpy(),mesh.faces)
        result=(value(v),(value(v+fd_step*d)-value(v-fd_step*d))/(2*fd_step))
    if not all(bool(torch.isfinite(x)) for x in result):
        raise FloatingPointError('nonfinite value or derivative')
    return tuple(float(x) for x in result)
