#!/usr/bin/env python3
"""m30442 INDEPENDENT cross-check of the BEM-SPHERE-SHELL-ELEC solve.

Independence:
  * row-sum invariant: for a closed surface, S @ 1 = R (interior potential of
    unit density on a sphere of radius R). Checked directly on the assembled
    matrix -- a pure mathematical property, no BEM solve involved.
  * exact density: the single-layer density is analytically constant on each
    sphere; the BEM sigma is compared to it.
  * independent quadrature: the single-layer potential is re-evaluated at gap
    points with a FINE tensor-product Gauss-Legendre rule on the spherical
    panels (independent of the Duffy rule used inside the m30402 code).
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorbem.geometry3d import icosphere
from tensorbem.spherical_panels3d import (
    assemble_single_layer_spherical,
    spherical_panel_centroids,
    spherical_panel_quadrature,
)
from tensorbem.kernels3d import leggauss

a, b, V0 = 1.0, 2.0, 1.0
sub = 3
inner = icosphere(sub, radius=a)
outer = icosphere(sub, radius=b)
n_a, n_b = inner.panel_count, outer.panel_count
print(f"panels: inner={n_a} outer={n_b}")

# ---- assemble (code under test) ----
S_aa = assemble_single_layer_spherical(inner, a)
S_bb = assemble_single_layer_spherical(outer, b)

# ---- (1) row-sum invariant: S @ 1 = R ----
rs_a = S_aa.sum(axis=1)
rs_b = S_bb.sum(axis=1)
print(f"[1] row-sum inner:  mean={rs_a.mean():.12f}  (want a={a})  maxdev={np.abs(rs_a-a).max():.3e}")
print(f"    row-sum outer:  mean={rs_b.mean():.12f}  (want b={b})  maxdev={np.abs(rs_b-b).max():.3e}")

# ---- cross blocks (independent Duffy, same as run.py) ----
from tensorbem.kernels3d import duffy_quadrature_batch, fundamental_solution_3d
fa = inner.vertices[inner.faces]; fb = outer.vertices[outer.faces]
ca = spherical_panel_centroids(fa[:,0], fa[:,1], fa[:,2], a)
cb = spherical_panel_centroids(fb[:,0], fb[:,1], fb[:,2], b)
qa, wa = spherical_panel_quadrature(fa[:,0], fa[:,1], fa[:,2], a, order=8)
qb, wb = spherical_panel_quadrature(fb[:,0], fb[:,1], fb[:,2], b, order=8)
S_ab = np.empty((n_a, n_b)); S_ba = np.empty((n_b, n_a))
for i in range(n_a):
    r = np.linalg.norm(ca[i][None,None,:] - qb, axis=2)
    S_ab[i] = np.sum(fundamental_solution_3d(r) * wb, axis=1)
for i in range(n_b):
    r = np.linalg.norm(cb[i][None,None,:] - qa, axis=2)
    S_ba[i] = np.sum(fundamental_solution_3d(r) * wa, axis=1)
S = np.block([[S_aa, S_ab],[S_ba, S_bb]])
phi = np.concatenate([np.full(n_a, V0), np.zeros(n_b)])
sigma = np.linalg.solve(S, phi)
sigma_a, sigma_b = sigma[:n_a], sigma[n_a:]

# ---- (2) exact constant density ----
sig_in_exact = V0 * b / (a * (b - a))     # = 2.0
sig_out_exact = -sig_in_exact * a**2 / b**2  # = -0.5
print(f"[2] sigma_in : BEM mean={sigma_a.mean():.12f}  exact={sig_in_exact}  rel={abs(sigma_a.mean()-sig_in_exact)/abs(sig_in_exact):.3e}")
print(f"    sigma_out: BEM mean={sigma_b.mean():.12f}  exact={sig_out_exact}  rel={abs(sigma_b.mean()-sig_out_exact)/abs(sig_out_exact):.3e}")
print(f"    sigma_in spread (max-min)={sigma_a.max()-sigma_a.min():.3e}  (exact: constant)")

# ---- (3) independent fine Gauss-Legendre single-layer evaluation ----
def fine_spherical_quadrature(v0, v1, v2, R, n=24):
    """Independent: Duffy-mapped tensor-product Gauss-Legendre on the flat
    triangle (square [0,1]^2 -> triangle via u=s(1-t), v=s t, Jacobian s),
    then radial projection with exact area Jacobian. Different code path and
    node count than the m30402 Duffy rule."""
    s_gl, ws = leggauss(n)
    s = 0.5*(s_gl+1.0); ws = 0.5*ws
    t_gl, wt = leggauss(n)
    t = 0.5*(t_gl+1.0); wt = 0.5*wt
    S, T = np.meshgrid(s, t, indexing="ij")
    W = ((ws[:, None]*wt[None, :]) * S).ravel()  # include Duffy Jacobian s
    u = (S*(1.0-T)).ravel(); v = (S*T).ravel()   # reference-triangle coords
    pts = v0[:,None,:] + u[None,:,None]*(v1[:,None,:]-v0[:,None,:]) + v[None,:,None]*(v2[:,None,:]-v0[:,None,:])
    pn = np.linalg.norm(pts, axis=2)
    proj = R * pts / pn[...,None]
    d = np.abs(np.einsum('ij,ij->i', v0, np.cross(v1-v0, v2-v0))) / np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1)
    jac = np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1)
    wts = W[None,:] * (jac[:,None] * (R*R*d[:,None] / pn**3))
    return proj.reshape(len(v0), -1, 3), wts.reshape(len(v0), -1)

def exact_V(r):
    return V0 * a * (b/r - 1.0) / (b - a)

print("[3] independent fine-GL single-layer potential at gap points:")
# use the BEM density, evaluate with the independent quadrature
qa2, wa2 = fine_spherical_quadrature(fa[:,0], fa[:,1], fa[:,2], a)
qb2, wb2 = fine_spherical_quadrature(fb[:,0], fb[:,1], fb[:,2], b)
for r in (1.05, 1.25, 1.5, 1.75, 1.95):
    x = np.array([0.0, 0.0, r])
    val = 0.0
    ra = np.linalg.norm(x[None,None,:] - qa2, axis=2)
    val += np.sum(sigma_a[:,None] * wa2 / (4*np.pi*ra))
    rb = np.linalg.norm(x[None,None,:] - qb2, axis=2)
    val += np.sum(sigma_b[:,None] * wb2 / (4*np.pi*rb))
    ref = exact_V(r)
    print(f"    r={r}: BEM(indep-GL)={val:.12f}  exact={ref:.12f}  rel={abs(val-ref)/abs(ref):.3e}")

# ---- (4) boundary Dirichlet check (potential on surfaces) ----
print("[4] potential on surfaces (Dirichlet data):")
# evaluate at collocation points (on-sphere) using independent quadrature
for i in range(0, n_a, n_a//8):
    x = ca[i]
    val = 0.0
    ra = np.linalg.norm(x[None,None,:] - qa2, axis=2)
    val += np.sum(sigma_a[:,None] * wa2 / (4*np.pi*ra))
    rb = np.linalg.norm(x[None,None,:] - qb2, axis=2)
    val += np.sum(sigma_b[:,None] * wb2 / (4*np.pi*rb))
    print(f"    inner surface pt {i}: {val:.12f}  (want V0={V0})")
for i in range(0, n_b, n_b//8):
    x = cb[i]
    val = 0.0
    ra = np.linalg.norm(x[None,None,:] - qa2, axis=2)
    val += np.sum(sigma_a[:,None] * wa2 / (4*np.pi*ra))
    rb = np.linalg.norm(x[None,None,:] - qb2, axis=2)
    val += np.sum(sigma_b[:,None] * wb2 / (4*np.pi*rb))
    print(f"    outer surface pt {i}: {val:.12f}  (want 0)")
