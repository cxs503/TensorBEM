#!/usr/bin/env python3
"""Generate figures for the BEM-EDGE-CRACK-SIF benchmark report."""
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

from tensorbem.crack_sif import solve_edge_crack_sif

SIGMA = 100.0e6
A = 0.01
YOUNG = 2.0e11
POISSON = 0.3
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- Figure 1: COD / DD profile (constant-DD, n=1280) ----
r = solve_edge_crack_sif(
    sigma=SIGMA, a=A, young=YOUNG, poisson=POISSON,
    n_elements=1280, method="constant", n_fit=3,
)
x_norm = r.cod_profile_x / A
dd_norm = r.cod_profile_got / (4 * SIGMA / r.e_prime * A)
# analytical half-ellipse reference: D = 4 sigma/E' sqrt(a^2-x^2)
ref_norm = np.sqrt(np.clip(1 - x_norm ** 2, 0, None))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x_norm, ref_norm, "k-", linewidth=2, label="Half-ellipse $4\\sigma/E\'\\,\\sqrt{a^2-x^2}$")
ax.plot(x_norm, dd_norm, "r.", markersize=2, label="TensorBEM constant-DD (n=1280)")
ax.set_xlabel("$x/a$")
ax.set_ylabel("$D_y(x) / (4\\sigma a/E\')$")
ax.set_title("BEM-EDGE-CRACK-SIF: crack-opening displacement profile")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "cod_profile.png", dpi=150)
plt.close(fig)
print(f"Figure: {FIG_DIR / 'cod_profile.png'}")

# ---- Figure 2: Convergence (constant-DD) ----
results = json.loads((HERE / "results.json").read_text())
conv = results["convergence_study"]
n_vals = [c["n_elements"] for c in conv]
errs = [c["error_pct"] for c in conv]

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogx(n_vals, errs, "bo-", linewidth=2, markersize=8)
ax.axhline(y=2.0, color="r", linestyle="--", alpha=0.7, label="2% tolerance")
ax.axhline(y=1.0, color="g", linestyle="--", alpha=0.7, label="1%")
ax.set_xlabel("Number of constant-DD elements")
ax.set_ylabel("SIF relative error (%)")
ax.set_title("BEM-EDGE-CRACK-SIF: convergence (constant-DD, n_fit=3)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "convergence.png", dpi=150)
plt.close(fig)
print(f"Figure: {FIG_DIR / 'convergence.png'}")

# ---- Figure 3: SIF comparison bar ----
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Tada ref\n(1.12$\\sigma\\sqrt{\\pi a}$)", "TensorBEM\n(constant-DD)", "TensorBEM\n(Chebyshev)"]
values = [r.sif_ref / 1e6, r.sif_got / 1e6, results["secondary_solve"]["K_got_MPa_sqrt_m"]]
colors = ["#2196F3", "#4CAF50", "#FF9800"]
bars = ax.bar(labels, values, color=colors, width=0.55)
ax.set_ylabel("$K_I$ (MPa·√m)")
ax.set_title("BEM-EDGE-CRACK-SIF: SIF comparison")
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{val:.3f}", ha="center", va="bottom", fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(FIG_DIR / "sif_comparison.png", dpi=150)
plt.close(fig)
print(f"Figure: {FIG_DIR / 'sif_comparison.png'}")
