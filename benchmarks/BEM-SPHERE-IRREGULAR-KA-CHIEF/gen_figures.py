#!/usr/bin/env python3
"""Generate figures for BEM-SPHERE-IRREGULAR-KA-CHIEF benchmark report."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import spherical_jn, spherical_yn, eval_legendre

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorbem.acoustic3d import (
    solve_rigid_scattering,
    far_field_amplitude,
    rigid_sphere_mie_coefficients,
)
from tensorbem.geometry3d import icosphere

# Load results
results_path = Path(__file__).resolve().parent / "results.json"
with open(results_path) as f:
    results = json.load(f)

sigma_mie = results["reference"]["sigma_mie_m2"]
k = results["params"]["wavenumber_rad_m"]
radius = results["params"]["radius_m"]
direction = np.array(results["params"]["incident_direction"])
n_chief = results["params"]["n_chief"]

runs = results["runs"]

# Figure 1: Bar chart comparing sigma values
fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(runs))
width = 0.25

control_sigmas = [r["control"]["sigma_m2"] for r in runs]
chief_sigmas = [r["chief"]["sigma_m2"] for r in runs]
panel_labels = [f"{r['panels']} panels" for r in runs]

bars1 = ax.bar(x - width, control_sigmas, width, label="Control (no CHIEF)", color="#e74c3c", alpha=0.85)
bars2 = ax.bar(x, chief_sigmas, width, label=f"CHIEF (n={n_chief})", color="#2ecc71", alpha=0.85)
bars3 = ax.bar(x + width, [sigma_mie] * len(runs), width, label="Mie series (exact)", color="#3498db", alpha=0.85)

ax.axhline(y=sigma_mie, color="#3498db", linestyle="--", alpha=0.5, linewidth=1)
ax.set_xlabel("Mesh resolution", fontsize=12)
ax.set_ylabel("Scattering cross-section σ (m²)", fontsize=12)
ax.set_title("Rigid sphere scattering at ka=π (first irregular frequency)", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(panel_labels)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)

for i, (ctrl, chief) in enumerate(zip(control_sigmas, chief_sigmas)):
    err_c = abs(ctrl / sigma_mie - 1) * 100
    err_h = abs(chief / sigma_mie - 1) * 100
    ax.text(i - width, ctrl + 0.05, f"err={err_c:.1f}%", ha="center", fontsize=8, color="#c0392b")
    ax.text(i, chief + 0.05, f"err={err_h:.1f}%", ha="center", fontsize=8, color="#27ae60")

plt.tight_layout()
fig.savefig(str(results_path.parent / "fig01_cross_section_comparison.png"), dpi=150)
plt.close(fig)
print("Saved fig01_cross_section_comparison.png")

# Figure 2: Directivity comparison (horizontal plane)
fig, ax = plt.subplots(figsize=(10, 6))

theta_horiz = np.pi / 2
phi_azimuths = np.linspace(0, 2 * math.pi, 180, endpoint=False)
horiz_dirs = np.column_stack([
    np.sin(theta_horiz) * np.cos(phi_azimuths),
    np.sin(theta_horiz) * np.sin(phi_azimuths),
    np.cos(theta_horiz) * np.ones_like(phi_azimuths),
])

mesh_1280 = icosphere(3, radius)

sol_ctrl = solve_rigid_scattering(mesh_1280, k, direction, chief_points=np.zeros((0, 3)), n_chief=0)
pattern_ctrl = far_field_amplitude(mesh_1280, k, sol_ctrl.phi, sol_ctrl.normal_velocity, horiz_dirs)

sol_chief = solve_rigid_scattering(mesh_1280, k, direction, chief_points=None, n_chief=n_chief)
pattern_chief = far_field_amplitude(mesh_1280, k, sol_chief.phi, sol_chief.normal_velocity, horiz_dirs)

# Mie series for comparison (vectorized)
R = 10.0
r_vals = np.linalg.norm(horiz_dirs, axis=1) * R
cos_theta = horiz_dirs[:, 0]  # direction of incidence is [1,0,0]
coeffs = rigid_sphere_mie_coefficients(k, radius)
mie_f = np.zeros(len(phi_azimuths), dtype=np.complex128)
for n, coeff in enumerate(coeffs):
    if abs(coeff) <= 1e-14:
        continue
    hankel = spherical_jn(n, k * r_vals) + 1j * spherical_yn(n, k * r_vals)
    # Use scipy's eval_legendre for vectorized Legendre polynomials
    Pn = eval_legendre(n, cos_theta)
    mie_f += (2 * n + 1) * (1j ** n) * coeff * hankel * Pn

ax.plot(np.degrees(phi_azimuths), np.abs(pattern_ctrl), "r--", label="Control (no CHIEF)", linewidth=1.5, alpha=0.7)
ax.plot(np.degrees(phi_azimuths), np.abs(pattern_chief), "g-", label=f"CHIEF (n={n_chief})", linewidth=2)
ax.plot(np.degrees(phi_azimuths), np.abs(mie_f), "b:", label="Mie series (exact)", linewidth=2)

ax.set_xlabel("Azimuth angle φ (degrees)", fontsize=12)
ax.set_ylabel("|f(φ)| (far-field amplitude)", fontsize=12)
ax.set_title(f"Horizontal directivity at ka=π (1280 panels, R={R} m)", fontsize=13)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
ax.set_xlim(-10, 370)

plt.tight_layout()
fig.savefig(str(results_path.parent / "fig02_directivity.png"), dpi=150)
plt.close(fig)
print("Saved fig02_directivity.png")

# Figure 3: Convergence study
fig, ax = plt.subplots(figsize=(8, 5))

panels = [r["panels"] for r in runs]
ctrl_errs = [r["control"]["rel_error"] for r in runs]
chief_errs = [r["chief"]["rel_error"] for r in runs]

ax.semilogy(panels, ctrl_errs, "ro-", label="Control (no CHIEF)", linewidth=2, markersize=8)
ax.semilogy(panels, chief_errs, "gs-", label=f"CHIEF (n={n_chief})", linewidth=2, markersize=8)
ax.axhline(y=0.02, color="g", linestyle="--", alpha=0.5, label="2% tolerance")
ax.axhline(y=0.05, color="r", linestyle="--", alpha=0.5, label="5% control floor")

ax.set_xlabel("Number of panels", fontsize=12)
ax.set_ylabel("Relative error |σ_BEM/σ_Mie - 1|", fontsize=12)
ax.set_title("Convergence at ka=π (irregular frequency)", fontsize=13)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
fig.savefig(str(results_path.parent / "fig03_convergence.png"), dpi=150)
plt.close(fig)
print("Saved fig03_convergence.png")

print("All figures generated.")
