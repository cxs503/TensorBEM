#!/usr/bin/env python3
"""Generate report figures for BEM-HASKIND-HEMISPHERE (m33049).

All numbers are injected from the benchmark results.json (zero hand-copy).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

RESULTS = json.loads((REPO_ROOT / "benchmarks/BEM-HASKIND-HEMISPHERE/results.json").read_text())
OUT = REPO_ROOT / "benchmarks/BEM-HASKIND-HEMISPHERE"
OUT.mkdir(parents=True, exist_ok=True)

kas = [r["ka"] for r in RESULTS]
res = [r["haskind_residual"] for r in RESULTS]
b33 = [r["b33_dimless"] for r in RESULTS]
b33f = [r["b33_far_dimless"] for r in RESULTS]
a33 = [r["a33_dimless"] for r in RESULTS]
ref_b33 = [r["ref_b33_dimless"] for r in RESULTS]
ref_b33f = [r["ref_b33_far_dimless"] for r in RESULTS]
ref_a33 = [r["ref_a33_dimless"] for r in RESULTS]

# --- Figure 1: Haskind residual vs ka (log scale) ---
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(kas, res, "bo-", markersize=7, label="Haskind residual |B33$^{far}$-B33|/B33")
ax.axhline(0.05, color="r", ls="--", lw=1.2, label="5% gate")
ax.axhline(0.01, color="orange", ls=":", lw=1.0, label="1% (reference-grade)")
ax.set_xlabel("ka")
ax.set_ylabel("Haskind residual (dimensionless)")
ax.set_title("Haskind relation residual vs ka — floating hemisphere, heave\n(1024-panel Kelvin BEM, CHIEF on)")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_haskind_residual_vs_ka.png", dpi=150)
plt.close(fig)

# --- Figure 2: B33 near-field vs far-field vs Hulme reference ---
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(kas, b33, "bo-", markersize=7, label="B33 (near-field, BEM)")
ax.plot(kas, b33f, "gs--", markersize=7, label="B33$^{far}$ (far-field, Kochin)")
ax.plot(kas, ref_b33, "kx-", markersize=8, lw=1.5, label="Hulme (1982) reference")
ax.set_xlabel("ka")
ax.set_ylabel("dimensionless damping B33/($\\rho\\,\\omega\\,\\nabla$)")
ax.set_title("Heave radiation damping: near-field vs far-field vs Hulme reference")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_b33_near_far_vs_hulme.png", dpi=150)
plt.close(fig)

# --- Figure 3: A33 vs Hulme reference ---
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(kas, a33, "bo-", markersize=7, label="A33 (BEM)")
ax.plot(kas, ref_a33, "kx-", markersize=8, lw=1.5, label="Hulme (1982) reference")
ax.set_xlabel("ka")
ax.set_ylabel("dimensionless added mass A33/($\\rho\\,\\nabla$)")
ax.set_title("Heave added mass vs Hulme reference")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_a33_vs_hulme.png", dpi=150)
plt.close(fig)

# --- Figure 4: convergence (256 vs 1024 panels) ---
# Re-run the cheap 256-panel cell at the same ka set for the convergence panel
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d, far_field_damping_matrix_3d, solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh
RADIUS = 1.0; DENSITY = 1025.0; GRAVITY = 9.80665
res_256 = []
for ka in [0.5, 1.0, 2.0, 3.0]:
    nu = ka / RADIUS
    omega = math.sqrt(GRAVITY * nu)
    mesh = hemisphere_hull_mesh(subdivisions=3, radius=RADIUS)
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(mesh, nu, modes=(2,), density=DENSITY, gravity=GRAVITY, operators=ops)
    B33 = float(rad.damping[0, 0])
    B33f = float(far_field_damping_matrix_3d(mesh, rad, density=DENSITY, gravity=GRAVITY)[0, 0])
    res_256.append(abs(B33f - B33) / max(abs(B33), abs(B33f), 1e-30))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy([0.5, 1.0, 2.0, 3.0], res_256, "rs--", markersize=7, label="256 panels")
ax.semilogy([0.5, 1.0, 2.0, 3.0], [r["haskind_residual"] for r in RESULTS if r["ka"] in (0.5, 1.0, 2.0, 3.0)], "bo-", markersize=7, label="1024 panels")
ax.axhline(0.05, color="r", ls="--", lw=1.2, label="5% gate")
ax.set_xlabel("ka")
ax.set_ylabel("Haskind residual (dimensionless)")
ax.set_title("Haskind residual: mesh convergence (256 vs 1024 panels)")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_haskind_convergence.png", dpi=150)
plt.close(fig)

print("figures written to", OUT)
