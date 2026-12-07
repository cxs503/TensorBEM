#!/usr/bin/env python3
"""Field figure for the report: total pressure field around the rigid sphere
(ka=1.0, 1280 panels), BEM vs exact Mie total field, x-z plane slice."""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

RADIUS = 1.0
KA = 1.0
K = KA / RADIUS
C = 1500.0
RHO = 1025.0
OMEGA = K * C
INCIDENT = np.array([1.0, 0.0, 0.0])

t0 = time.time()
mesh = icosphere(3, RADIUS)
# ROBUST solve (normal equations + gesv): the production lstsq path is broken
# on the loong64 cluster nodes (see diag_lstsq.py); this figure shows the
# solver's true field accuracy.
q = -1j * K * (mesh.normals @ INCIDENT) * np.exp(1j * K * (mesh.centroids @ INCIDENT))
layers = ac.assemble_helmholtz_layer_matrices(mesh, K)
matrix = 0.5 * np.eye(layers.panel_count, dtype=np.complex128) - layers.double_layer
rhs = -(layers.single_layer @ q)
chief_pts = ac.interior_chief_points(mesh, 5)
interior = ac.assemble_helmholtz_layer_matrices(mesh, K, targets=chief_pts)
A = np.vstack([matrix, interior.double_layer])
b = np.concatenate([rhs, interior.single_layer @ q])
phi = np.linalg.solve(A.conj().T @ A, A.conj().T @ b)
res = float(np.linalg.norm(A @ phi - b) / np.linalg.norm(b))
assert res < 1e-3, f"residual guard: {res:.3e}"
sol = type("S", (), {"phi": phi, "normal_velocity": q})()
print(f"solve {time.time()-t0:.1f}s (gesv, residual {res:.2e})", flush=True)

# x-z plane grid (y=0), box [-3,3]^2, skip inside sphere
nx = nz = 150
xs = np.linspace(-3.0, 3.0, nx)
zs = np.linspace(-3.0, 3.0, nz)
X, Z = np.meshgrid(xs, zs)
R = np.sqrt(X**2 + Z**2)
mask = R > RADIUS * 1.02
pts = np.stack([X[mask], np.zeros(mask.sum()), Z[mask]], axis=1)
print(f"field points: {len(pts)}", flush=True)

t0 = time.time()
phi_s = ac.field_potential(mesh, K, sol.phi, sol.normal_velocity, pts)
phi_inc = np.exp(1j * K * pts[:, 0])
p_bem = 1j * OMEGA * RHO * (phi_inc + phi_s)
print(f"field eval {time.time()-t0:.1f}s", flush=True)

# exact Mie total field (own vectorized implementation; the repo's
# rigid_sphere_scattered_potential only accepts scalar r - noted as friction)
from scipy.special import spherical_jn, spherical_yn, lpmv
t0 = time.time()
r = np.linalg.norm(pts, axis=1)
cos_t = pts[:, 0] / r  # incidence along +x
phi_s_exact = np.zeros(len(pts), dtype=np.complex128)
for n in range(40):
    dj = float(spherical_jn(n, KA, derivative=True))
    dy = float(spherical_yn(n, KA, derivative=True))
    A = -dj / (dj + 1j * dy)
    if abs(A) < 1e-14:
        continue
    hn = spherical_jn(n, K * r) + 1j * spherical_yn(n, K * r)
    phi_s_exact += (2 * n + 1) * (1j ** n) * A * hn * lpmv(0, n, cos_t)
p_exact = 1j * OMEGA * RHO * (phi_inc + phi_s_exact)
print(f"exact field {time.time()-t0:.1f}s", flush=True)

dev = np.abs(p_bem - p_exact) / np.abs(p_exact)
print(f"max |p| rel dev (outside 1.02a): {dev.max()*100:.2f}%")
print(f"mean |p| rel dev: {dev.mean()*100:.2f}%")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
cmap = "viridis"
for ax, (title, p) in zip(axes, [
    ("BEM total pressure |p|", np.abs(p_bem)),
    ("Mie exact total pressure |p|", np.abs(p_exact)),
    ("relative deviation |p_bem-p_mie|/|p_mie|", dev),
]):
    P = np.full((nz, nx), np.nan)
    P[mask] = p
    im = ax.pcolormesh(X, Z, P, cmap=cmap, shading="auto")
    ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False, color="red", lw=1.5))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle(f"Rigid sphere total pressure field, ka={KA} (1280 panels), x-z plane", y=1.02)
p_out = HERE / "fig_pressure_field.png"
fig.savefig(p_out, dpi=150, bbox_inches="tight")
print(f"saved {p_out}")

# stash numbers for the report
import json
out = {
    "ka": KA,
    "panel_count": int(mesh.panel_count),
    "n_field_points": int(len(pts)),
    "max_rel_dev_pct": float(dev.max() * 100),
    "mean_rel_dev_pct": float(dev.mean() * 100),
}
(HERE / "field_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
