#!/usr/bin/env python3
"""Generate report figures for BEM-HULME-HEMISPHERE-DIFF-HIGHKA (m32134)."""
import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d, solve_diffraction_3d)
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation

KA, R, RHO, G, A = 3.0, 1.0, 1025.0, 9.80665, 1.0
NORM = RHO * G * A * R**2
runs = json.loads((HERE / "results.json").read_text())
ref = hulme_hemisphere_radiation(KA, radius=R, amplitude=A, density=RHO,
                                 gravity=G, n_terms=144, quad_order=288)
ref_Fx, ref_Fz = ref.excitation_force_x.real / NORM, ref.excitation_force_z.real / NORM

# ---- Fig 1: force comparison vs reference (256 vs 1024 panels) ----
fig, ax = plt.subplots(figsize=(7, 4.5))
panels = [r["panels"] for r in runs]
fx = [r["Fx_norm"] for r in runs]
fz = [r["Fz_norm"] for r in runs]
x = np.arange(len(panels))
w = 0.35
ax.bar(x - w/2, fx, w, label="BEM $F_x$ (256/1024 panels)", color="#2196F3")
ax.bar(x + w/2, fz, w, label="BEM $F_z$ (256/1024 panels)", color="#FF9800")
ax.axhline(ref_Fx, color="#2196F3", ls="--", lw=1.5,
           label=f"Hulme ref $F_x$ = {ref_Fx:.4f}")
ax.axhline(ref_Fz, color="#FF9800", ls="--", lw=1.5,
           label=f"Hulme ref $F_z$ = {ref_Fz:.4f}")
for i, r in enumerate(runs):
    ax.annotate(f"{r['rel_err_Fx']:.2%}", (x[i]-w/2, r["Fx_norm"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.annotate(f"{r['rel_err_Fz']:.2%}", (x[i]+w/2, r["Fz_norm"]),
                textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)
ax.set_xticks(x, [f"{p} panels" for p in panels])
ax.set_ylabel("F/(rho g A a$^2$), real part")
ax.set_title("Hemisphere head-on diffraction, ka=3.0: BEM vs Hulme (1982)\n"
             "(annotations = relative error)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_forces_vs_hulme.png", dpi=140)
plt.close(fig)

# ---- Fig 2: scattered-potential field on the hemisphere (1024 panels) ----
mesh = hemisphere_hull_mesh(subdivisions=4, radius=R)
nu = KA / R
ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
res = solve_diffraction_3d(mesh=mesh, nu=nu, amplitude=A, wave_angle=0.0,
                           density=RHO, gravity=G, operators=ops)
verts = np.asarray(mesh.vertices)
# panel centroids
faces = np.asarray(mesh.faces)
cent = verts[faces].mean(axis=1)
phi = np.arctan2(cent[:, 1], cent[:, 0])
theta = np.arccos(np.clip(-cent[:, 2] / R, -1, 1))  # polar angle from -z
psi = np.angle(res.scattered_potential)
amp = np.abs(res.scattered_potential)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
sc = axes[0].scatter(cent[:, 0], cent[:, 1], c=amp, cmap="viridis", s=6)
axes[0].add_patch(plt.Circle((0, 0), R, fill=False, color="k", lw=1))
axes[0].set_aspect("equal")
axes[0].set_title("|scattered potential| (top view)")
axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
fig.colorbar(sc, ax=axes[0], label="|phi_s|")
sc2 = axes[1].scatter(cent[:, 0], cent[:, 2], c=psi, cmap="coolwarm", s=6)
axes[1].add_patch(plt.Circle((0, 0), R, fill=False, color="k", lw=1))
axes[1].set_aspect("equal")
axes[1].set_title("arg(scattered potential)")
axes[1].set_xlabel("x"); axes[1].set_ylabel("z")
fig.colorbar(sc2, ax=axes[1], label="phase (rad)")
fig.suptitle("ka=3.0, 1024 panels, head-on waves (wave_angle=0)", y=1.02)
fig.tight_layout()
fig.savefig(HERE / "fig_scattered_potential.png", dpi=140,
            bbox_inches="tight")
plt.close(fig)

out = {}
for name in ("fig_forces_vs_hulme.png", "fig_scattered_potential.png"):
    out[name] = base64.b64encode((HERE / name).read_bytes()).decode()
(HERE / "figures_b64.json").write_text(json.dumps(out))
print("figures written:", list(out))
