#!/usr/bin/env python3
"""Generate report figures for BEM-2D-ACOUSTIC-IMPED-CYL (m34979).

Produces:
  fig1_farfield.png   : far-field |p_s| vs angle, BEM(1024) vs exact Hankel
  fig2_convergence.png: worst-angle rel error vs panel count (log-log)
  fig3_field.png      : total-pressure field (real part) around the cylinder
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv, hankel1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import solve_helmholtz_impedance, helmholtz_impedance_far_field

a, ka, eta = 0.1, 1.0, 0.5
k = ka / a
n_max = 80

def _jn_prime(n, x): return 0.5*(jv(n-1,x)-jv(n+1,x))
def _hn1_prime(n, x): return 0.5*(hankel1(n-1,x)-hankel1(n+1,x))
def An(n):
    return (-1j**n)*(_jn_prime(n,ka)+1j*eta*ka*jv(n,ka))/(_hn1_prime(n,ka)+1j*eta*ka*hankel1(n,ka))
def exact_ps(kr, theta):
    return sum(An(n)*hankel1(n,kr)*np.exp(1j*n*theta) for n in range(-n_max,n_max+1))
def exact_total(kr, theta):
    return sum(((1j**n)*jv(n,ka)+An(n)*hankel1(n,ka))*np.exp(1j*n*theta) for n in range(-n_max,n_max+1))

panels = 1024
mesh = regular_polygon(panels, a)
res = solve_helmholtz_impedance(mesh, k, eta, incident_angle=0.0, panel_nodes=12, chief_points="auto")

# ---- Fig 1: far-field |p_s| vs angle ----
th = np.linspace(0, 2*np.pi, 181)
r_far = 10*a
pts = np.column_stack((r_far*np.cos(th), r_far*np.sin(th)))
ps_bem = helmholtz_impedance_far_field(mesh, res, pts, panel_nodes=12)
ps_ex = np.array([exact_ps(k*r_far, t) for t in th])
deg = np.degrees(th)
plt.figure(figsize=(7,4.5))
plt.plot(deg, np.abs(ps_ex), 'k-', lw=2, label='exact Hankel series')
plt.plot(deg, np.abs(ps_bem), 'r--', lw=1.5, label='BEM (1024 panels)')
plt.xlabel('observation angle (deg)'); plt.ylabel('|p_s| / p0')
plt.title('Far-field scattered pressure, impedance cylinder (ka=1, eta=0.5)')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(HERE/'fig1_farfield.png', dpi=130); plt.close()

# ---- Fig 2: convergence ----
sweep = json.load(open(HERE/'results_sweep.json'))
dens = sorted(int(d) for d in sweep.keys() if 'max_relative_error' in sweep.get(d, {}))
errs = [sweep[str(d)]['max_relative_error'] for d in dens]
plt.figure(figsize=(6,4.5))
plt.loglog(dens, errs, 'o-', color='tab:blue', lw=2, label='worst-angle rel error')
plt.axhline(0.02, color='r', ls=':', lw=1.5, label='2% tolerance')
plt.xlabel('panel count'); plt.ylabel('max rel error in |p_s|')
plt.title('Mesh convergence (ka=1, eta=0.5)')
plt.legend(); plt.grid(alpha=0.3, which='both'); plt.tight_layout()
plt.savefig(HERE/'fig2_convergence.png', dpi=130); plt.close()

# ---- Fig 3: total-pressure field (real part) ----
# coarser grid + 256-panel BEM (visualization only; graded result is 1024)
r_grid = np.linspace(0.0, 0.55, 55)
th_grid = np.linspace(0, 2*np.pi, 110)
R, T = np.meshgrid(r_grid, th_grid)
X = R*np.cos(T); Y = R*np.sin(T)
# exclude interior (r < a)
mask = R >= a
grid_pts = np.column_stack((X[mask], Y[mask]))
# BEM total field = incident + scattered (representation)
mesh256 = regular_polygon(256, a)
res256 = solve_helmholtz_impedance(mesh256, k, eta, incident_angle=0.0, panel_nodes=12, chief_points="auto")
ps_grid = helmholtz_impedance_far_field(mesh256, res256, grid_pts, panel_nodes=12)
pi_grid = np.exp(1j*k*grid_pts[:,0])
ptot = pi_grid + ps_grid
Z = np.full(R.shape, np.nan); Z[mask] = ptot.real
plt.figure(figsize=(6.5,6))
cs = plt.contourf(X, Y, Z, levels=24, cmap='RdBu_r')
plt.colorbar(cs, label='Re[p_total] / p0')
theta_c = np.linspace(0, 2*np.pi, 200)
plt.plot(a*np.cos(theta_c), a*np.sin(theta_c), 'k-', lw=2)
plt.xlim(-0.6,0.6); plt.ylim(-0.6,0.6); plt.gca().set_aspect('equal')
plt.title('Total pressure field (real part), plane wave from left')
plt.xlabel('x / a'); plt.ylabel('y / a'); plt.tight_layout()
plt.savefig(HERE/'fig3_field.png', dpi=130); plt.close()

print("FIGURES_DONE")
print("fig1 farfield, fig2 convergence, fig3 field written")
