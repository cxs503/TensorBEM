#!/usr/bin/env python3
"""Generate audit figures for m35030 re-review of BEM-2D-ACOUSTIC-POINT-SRC.
Fig 1: far-field |p_tot| vs theta -- exact (verified no-i^n) vs BEM(1024) vs original buggy spec refs.
Fig 2: mesh convergence of BEM rel error (from m35024 verdict.json).
"""
import json, math
import numpy as np
from scipy.special import jv, yv, jvp, yvp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _s(n): return 1.0 if (n % 2 == 0) else -1.0
def J(n, z):  return _s(n)*jv(abs(n), z)
def H1(n, z): return _s(n)*(jv(abs(n), z) + 1j*yv(abs(n), z))
def Jp(n, z): return _s(n)*jvp(abs(n), z)
def H1p(n, z): return _s(n)*(jvp(abs(n), z) + 1j*yvp(abs(n), z))

a, ka, d = 1.0, 1.0, 3.0
k = ka/a
r = 10.0*a
N = 60
Cn = {n: -(0.25j)*Jp(n, k*a)*H1(n, k*d)/H1p(n, k*a) for n in range(-N, N+1)}

def p_tot(th):
    x, y = r*np.cos(th), r*np.sin(th)
    pI = 0.25j*H1(0, k*np.hypot(x-d, y))
    pS = sum(Cn[n]*H1(n, k*r)*np.exp(1j*n*th) for n in range(-N, N+1))
    return pI + pS

th_g = np.linspace(0, 2*np.pi, 720)
exact = np.array([abs(p_tot(t)) for t in th_g])

# BEM (1024) from re-run
bem_th = np.degrees([0.0, np.pi/2, np.pi])
bem = [0.053067716177498316, 0.07750201597026236, 0.051192713905305276]
# original buggy spec refs
orig = [0.08909877, 0.05961438, 0.06134911]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(np.degrees(th_g), exact, 'b-', lw=2, label='Exact (verified no-$i^n$ Hankel series)')
ax.plot(bem_th, bem, 'ro', ms=9, label='BEM 1024-panel (re-run)')
ax.plot(bem_th, orig, 'kx', ms=10, mew=2, label='Original spec refs (buggy formula)')
ax.set_xlabel('theta (deg)')
ax.set_ylabel('|p_tot| (Pa per unit source)')
ax.set_title('2-D rigid cylinder, point source (ka=1, d=3a): far-field |p_tot| at r=10a')
ax.set_xticks([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360])
ax.legend(loc='best', fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('audit_fig_farfield.png', dpi=130)
print("saved audit_fig_farfield.png")

# Fig 2: convergence
conv = {"128": [1.13e-04, 5.6e-05, 1.13e-04],
        "256": [2.82e-05, 1.41e-05, 2.82e-05],
        "512": [7.11e-06, 3.55e-06, 7.11e-06],
        "1024": [1.44e-06, 7.0e-07, 1.83e-06]}
panels = [128, 256, 512, 1024]
fig2, ax2 = plt.subplots(figsize=(7, 5))
for i, lab in enumerate(['theta=0', 'theta=90', 'theta=180']):
    ax2.plot(panels, [conv[str(p)][i] for p in panels], 'o-', label=lab)
ax2.axhline(0.02, color='r', ls='--', lw=1.5, label='tol 0.02')
ax2.set_xscale('log'); ax2.set_yscale('log')
ax2.set_xticks(panels); ax2.set_xticklabels([str(p) for p in panels])
ax2.set_xlabel('panels'); ax2.set_ylabel('rel error vs exact')
ax2.set_title('BEM mesh convergence (O(1/N), flat-panel curved boundary)')
ax2.legend(fontsize=9); ax2.grid(alpha=0.3, which='both')
fig2.tight_layout()
fig2.savefig('audit_fig_convergence.png', dpi=130)
print("saved audit_fig_convergence.png")
