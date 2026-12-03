#!/usr/bin/env python3
"""Figures for BEM-2D-CYL-DIPOLE (convergence + field comparison)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.solver import (  # noqa: E402
    evaluate_exterior_field,
    solve_laplace_exterior_dirichlet,
)

FIGDIR = HERE / "figures"
FIGDIR.mkdir(exist_ok=True)

results = json.loads((HERE / "results.json").read_text())
case = json.loads((HERE / "case.json").read_text())
p = case["params"]
a = float(p["a_m"])
E0 = float(p["E0_V_per_m"])
ref_A1 = float(results["reference"]["A1_V_m"])
rel_tol = float(case["tolerance"]["rel_tol"])

# ---- Figure 1: convergence of A_1 over the panel ladder -------------------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
Ns = [row["panels"] for row in results["ladder"]]
errs = [row["rel_error_A1"] for row in results["ladder"]]
ax.loglog(Ns, errs, "o-", color="tab:blue", label="BEM rel. error of $A_1$")
ax.axhline(rel_tol, color="tab:red", ls="--", lw=1, label=f"tolerance {rel_tol:g}")
ax.axhline(1.0, color="0.6", ls=":", lw=1)
ax.set_xlabel("panels $N$ (inscribed regular $N$-gon, $a=1$)")
ax.set_ylabel("rel. error of $A_1$")
ax.set_title("BEM-2D-CYL-DIPOLE: dipole coefficient convergence")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
orders = results["convergence_order_last3"]
ax.annotate(
    f"order $\\approx$ {orders[-1]:.2f} (last 3 levels)",
    xy=(Ns[-1], errs[-1]), xytext=(Ns[0] * 1.4, errs[-1] * 6),
    fontsize=8,
    arrowprops=dict(arrowstyle="->", lw=0.8),
)
fig.tight_layout()
fig.savefig(FIGDIR / "convergence.png", dpi=150)
plt.close(fig)

# ---- Figure 2: BEM exterior potential vs analytic on an annulus ------------
N = 256
mesh = regular_polygon(N, a)
centers = mesh.centers
boundary_values = 0.0 + E0 * centers[:, 0]
result = solve_laplace_exterior_dirichlet(mesh, boundary_values)

nr, nt = 96, 144
r = np.linspace(1.08, 5.0, nr)
th = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
R, TH = np.meshgrid(r, th, indexing="ij")
X = R * np.cos(TH)
Y = R * np.sin(TH)
pts = np.column_stack((R.ravel() * np.cos(TH.ravel()), R.ravel() * np.sin(TH.ravel())))
field = evaluate_exterior_field(mesh, result, pts)
bem = field.potential.reshape(nr, nt)
exact = E0 * a**2 * np.cos(TH) / R  # u' = E0 a^2 cos(theta)/r, phi_a = 0
diff = bem - exact

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
cmap = plt.get_cmap("coolwarm")
vmax = float(np.abs(exact).max())
im0 = axes[0].contourf(X, Y, exact, levels=24, cmap=cmap, vmin=-vmax, vmax=vmax)
axes[0].set_title("analytic $u' = E_0 a^2\\cos\\theta/r$")
im1 = axes[1].contourf(X, Y, bem, levels=24, cmap=cmap, vmin=-vmax, vmax=vmax)
axes[1].set_title("BEM exterior potential ($N=256$)")
vmaxd = float(np.abs(diff).max())
im2 = axes[2].contourf(X, Y, diff, levels=24, cmap=cmap, vmin=-vmaxd, vmax=vmaxd)
axes[2].set_title(f"BEM $-$ analytic, max $|\\Delta|={vmaxd:.2e}$ V")
for axx in axes:
    axx.set_aspect("equal")
    axx.set_xlabel("x")
    axx.set_ylabel("y")
fig.colorbar(im0, ax=axes[0], label="V")
fig.colorbar(im1, ax=axes[1], label="V")
fig.colorbar(im2, ax=axes[2], label="V")
fig.suptitle("2-D conducting cylinder, $a=1$ m, $E_0=1$ V/m, $\\phi_a=0$ (annulus $1.08a <= r <= 5a$)")
fig.tight_layout()
fig.savefig(FIGDIR / "field_comparison.png", dpi=150)
plt.close(fig)

print("figures written to", FIGDIR)
print("max |BEM - analytic| on annulus:", vmaxd)
