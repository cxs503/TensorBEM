#!/usr/bin/env python3
"""Generate figures for BEM-FLAT-PUNCH-HALFSPACE benchmark report."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path = [p for p in sys.path if 'm22267' not in p]
    sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.boussinesq_halfspace import (
    analytical_load,
    analytical_pressure,
    solve_flat_punch,
)

# --- Parameters ---
E = 200e9
nu = 0.3
a = 0.005
delta = 1e-5
mesh_levels = [100, 200, 400]

# --- Load results ---
results_path = REPO_ROOT / "benchmarks" / "BEM-FLAT-PUNCH-HALFSPACE" / "results.json"
with open(results_path) as f:
    data = json.load(f)

P_ref = data["P_ref"]
results = data["results"]
conv_rate = data["convergence_rate"]

# --- Figure 1: Pressure distribution ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

# Analytical pressure
r_ana = np.linspace(0, a * 0.999, 500)
p_ana = analytical_pressure(r_ana, a, E, nu, delta)

# BEM pressures for each mesh level
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for n in mesh_levels:
    res = solve_flat_punch(E, nu, a, delta, n_elements=n)
    ax.plot(res.pressure_r / a, res.pressure_got / 1e6, "--", color=colors[mesh_levels.index(n)],
            label=f"n={n}", linewidth=1.5, alpha=0.7)

ax.plot(r_ana / a, p_ana / 1e6, "k-", label="Analytical", linewidth=2)
ax.set_xlabel("r / a", fontsize=12)
ax.set_ylabel("p (MPa)", fontsize=12)
ax.set_title("Pressure distribution under rigid flat circular punch", fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1)

# Add inset showing the singularity using axes2
ax2 = fig.add_axes([0.58, 0.55, 0.35, 0.35])
r_zoom = np.linspace(a * 0.8, a * 0.999, 200)
p_zoom = analytical_pressure(r_zoom, a, E, nu, delta)
ax2.plot(r_zoom / a, p_zoom / 1e6, "k-", linewidth=2)
ax2.set_xlabel("r / a", fontsize=9)
ax2.set_ylabel("p (MPa)", fontsize=9)
ax2.set_title("Near edge", fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = REPO_ROOT / "benchmarks" / "BEM-FLAT-PUNCH-HALFSPACE" / "fig01_pressure.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure 1 saved to {fig_path}")

# --- Figure 2: Convergence ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

n_vals = [r["n_elements"] for r in results]
err_vals = [r["rel_error"] for r in results]
h_vals = [1.0 / n for n in n_vals]

ax.loglog(h_vals, err_vals, "o-", color="#1f77b4", markersize=8, label="BEM error")
ax.loglog(h_vals, [0.02] * len(h_vals), "r--", linewidth=1.5, label="Tolerance (2%)")

# Add convergence rate line
if len(h_vals) >= 2:
    log_h = np.log(np.array(h_vals))
    log_err = np.log(np.array(err_vals))
    slope, _ = np.polyfit(log_h, log_err, 1)
    h_fit = np.logspace(np.log10(h_vals[0]), np.log10(h_vals[-1]), 100)
    err_fit = err_vals[0] * (h_fit / h_vals[0]) ** slope
    ax.loglog(h_fit, err_fit, "k:", linewidth=1, alpha=0.5, label=f"O(h^{slope:.2f})")

ax.set_xlabel("h = 1/N", fontsize=12)
ax.set_ylabel("Relative error |P-P_ref|/P_ref", fontsize=12)
ax.set_title("Convergence: BEM load vs mesh refinement", fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = REPO_ROOT / "benchmarks" / "BEM-FLAT-PUNCH-HALFSPACE" / "fig02_convergence.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure 2 saved to {fig_path}")

# --- Figure 3: Load vs mesh ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

ax.plot(n_vals, [r["P_got"] for r in results], "o-", color="#1f77b4", markersize=8, label="BEM P")
ax.axhline(P_ref, color="r", linestyle="--", linewidth=1.5, label=f"Analytical P = {P_ref:.2f} N")

for r in results:
    ax.annotate(f"{r['rel_error']*100:.3f}%",
                xy=(r["n_elements"], r["P_got"]),
                xytext=(10, 10), textcoords="offset points",
                fontsize=9, color="gray")

ax.set_xlabel("Number of ring elements N", fontsize=12)
ax.set_ylabel("Total load P (N)", fontsize=12)
ax.set_title("Convergence of total load P", fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = REPO_ROOT / "benchmarks" / "BEM-FLAT-PUNCH-HALFSPACE" / "fig03_load_convergence.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure 3 saved to {fig_path}")

print("All figures generated.")
