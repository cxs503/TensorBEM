#!/usr/bin/env python3
"""Generate far-field comparison figure: BEM vs exact (full angle range)."""
import sys, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv, yv, jvp, yvp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from tensorbem.geometry import PanelMesh
from tensorbem.helmholtz import (
    assemble_helmholtz_double_layer,
    solve_helmholtz_neumann_direct,
)

def h1(n, z): return jv(n, z) + 1j * yv(n, z)
def h1p(n, z): return jvp(n, z) + 1j * yvp(n, z)

k, a, d, r_far = 1.0, 1.0, 3.0, 10.0
panels, panel_nodes = 1024, 12

# --- BEM solve (once) ---
angles = np.linspace(0, 2*math.pi, panels, endpoint=False)
vertices = np.column_stack([a*np.cos(angles), a*np.sin(angles)])
mesh = PanelMesh(vertices)
dists = np.hypot(mesh.centers[:,0]-d, mesh.centers[:,1])
phi_I = 0.25j * h1(0, k*dists)
phi, _, cond = solve_helmholtz_neumann_direct(mesh, k, phi_I, panel_nodes=panel_nodes)
print(f"BEM solved, cond={cond:.3f}")

# --- Exact: Fourier coefficients (once) ---
n_theta = 4096
tg = 2*math.pi*np.arange(n_theta)/n_theta
R = np.sqrt(a*a+d*d-2*a*d*np.cos(tg))
dpi = -0.25j*k*h1(1,k*R)*(a-d*np.cos(tg))/R
fourier = np.fft.fft(dpi)/n_theta
n_max = 60
Cn_arr = np.array([-fourier[n % n_theta]/(k*h1p(n, k*a)) for n in range(-n_max, n_max+1)])
Hn_arr = np.array([h1(n, k*r_far) for n in range(-n_max, n_max+1)])

# --- Far-field over full angle range ---
n_pts = 144
thetas = np.linspace(0, 2*math.pi, n_pts, endpoint=False)
bem_mag, exact_mag = [], []
for th in thetas:
    xf, yf = r_far*math.cos(th), r_far*math.sin(th)
    Hk = assemble_helmholtz_double_layer(mesh, k, targets=np.array([[xf,yf]]), panel_nodes=panel_nodes)
    phi_S = (Hk @ phi)[0]
    phi_I_far = 0.25j * h1(0, k*math.hypot(xf-d, yf))
    bem_mag.append(abs(phi_I_far + phi_S))
    pI = 0.25j*h1(0, k*math.hypot(xf-d, yf))
    pS = np.sum(Cn_arr * Hn_arr * np.exp(1j*np.arange(-n_max,n_max+1)*th))
    exact_mag.append(abs(pI+pS))

bem_mag = np.array(bem_mag)
exact_mag = np.array(exact_mag)
rel_err = np.abs(bem_mag - exact_mag)/exact_mag

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
deg = np.degrees(thetas)
ax.plot(deg, exact_mag, 'b-', lw=2, label='Exact (Hankel series)')
ax.plot(deg, bem_mag, 'r--', lw=1.5, label='BEM (1024 panels)')
ax.set_xlabel('theta (deg)')
ax.set_ylabel('|p_tot| (Pa)')
ax.set_title('Far-field total pressure, r=10a, ka=1, d=3a')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.semilogy(deg, rel_err, 'k-', lw=1.5)
ax.axhline(0.02, color='r', ls='--', label='tol = 2%')
ax.set_xlabel('theta (deg)')
ax.set_ylabel('rel. error')
ax.set_title(f'BEM vs exact (worst {rel_err.max():.1e})')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
out = Path(__file__).resolve().parent / "farfield_compare_m35019.png"
plt.savefig(out, dpi=150)
print(f"Figure saved: {out}")
print(f"Worst rel err: {rel_err.max():.2e}")
