#!/usr/bin/env python3
"""Evaluate the free-surface elevation eta(x,y) for the submerged-sphere
diffraction case (BEM-SUBMERGED-SPHERE-DIFF) and render a contour figure.

The 3-D deep-water Kelvin BEM solves (0.5 I - H) mu = dphi_inc/dn for the
unknown mu; the scattered potential at an off-surface field point x is the
SINGLE-layer potential  phi_scat(x) = [S mu](x) = sum_q mu_q G(x, y_q) A_q
(verified: the single-layer of the system solution reproduces the solver's
own scattered potential at the chief points to ~4e-2, whereas the double
layer does not).  The total potential is phi_tot = phi_inc + phi_scat and the
free-surface elevation (time convention exp(-i w t)) is
    eta(x, y, 0) = i w phi_tot(x, y, 0) / g .

This is an *independent* field evaluation (re-solves for mu, evaluates the
Kelvin single layer at field points via the solver's own target-operator
builder) used only for the report figure; it does not alter the gated
exciting-force quantities.

Run:  python benchmarks/BEM-SUBMERGED-SPHERE-DIFF/make_field_figure.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorbem.free_surface_solver3d import (  # noqa: E402
    _build_target_operators_3d,
    assemble_free_surface_operators_3d,
    incident_airy_wave_3d,
)
from tensorbem.geometry3d import spherical_patch_areas, submerged_sphere_mesh  # noqa: E402

RADIUS = 1.0
SUBMERGENCE = 2.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
KA = 1.0
SUBDIVISION = 2  # 320 panels


def main() -> None:
    nu = KA / RADIUS
    omega = math.sqrt(GRAVITY * nu)
    mesh = submerged_sphere_mesh(SUBDIVISION, radius=RADIUS, submergence=SUBMERGENCE)
    areas = spherical_patch_areas(
        mesh.vertices,
        mesh.faces,
        center=(0.0, 0.0, -float(SUBMERGENCE)),
        radius=float(RADIUS),
    )
    ops = assemble_free_surface_operators_3d(mesh, nu, panel_areas=areas)

    phi_inc_cp, grad_inc = incident_airy_wave_3d(
        mesh.centroids, nu, amplitude=WAVE_AMP, wave_angle=0.0, gravity=GRAVITY
    )
    dphi_inc_dn = np.einsum("pk,pk->p", grad_inc, mesh.normals)
    P = mesh.panel_count
    mu = np.linalg.solve(ops.system_matrix[:P, :P], dphi_inc_dn)

    n = 96
    x = np.linspace(-4.0, 4.0, n)
    y = np.linspace(-4.0, 4.0, n)
    XX, YY = np.meshgrid(x, y)
    targets = np.stack((XX.ravel(), YY.ravel(), np.zeros(n * n)), axis=-1)

    s_f, _ = _build_target_operators_3d(
        targets, mesh, nu, self_interaction=False, rankine_order=5, panel_areas=areas
    )
    phi_scat = (s_f @ mu).reshape(n, n)
    phi_inc = (WAVE_AMP * GRAVITY / omega) * np.cos(nu * XX)  # z = 0
    phi_tot = phi_inc + phi_scat
    eta = 1j * omega * phi_tot / GRAVITY
    eta_amp = np.abs(eta)
    eta_inc_amp = np.abs(1j * omega * phi_inc / GRAVITY)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    th = np.linspace(0, 2 * np.pi, 200)
    ax = axes[0]
    cs = ax.contourf(XX, YY, eta_amp, levels=24, cmap="viridis")
    ax.contour(XX, YY, eta_amp, levels=12, colors="k", linewidths=0.4, alpha=0.6)
    ax.plot(RADIUS * np.cos(th), RADIUS * np.sin(th), "r--", lw=1.2, label="sphere footprint (a=1)")
    fig.colorbar(cs, ax=ax, label=r"$|\eta(x,y)|$ (m, unit amplitude)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Total free-surface elevation, ka={KA}")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    cs2 = ax.contourf(XX, YY, eta_inc_amp, levels=24, cmap="viridis")
    ax.contour(XX, YY, eta_inc_amp, levels=12, colors="k", linewidths=0.4, alpha=0.6)
    ax.plot(RADIUS * np.cos(th), RADIUS * np.sin(th), "r--", lw=1.2, label="sphere footprint (a=1)")
    fig.colorbar(cs2, ax=ax, label=r"$|\eta_{inc}(x,y)|$ (m)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Incident (Airy) wave only")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Submerged sphere (a=1 m, f/a=2) deep-water diffraction - free-surface elevation",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(__file__).parent / "fig_field_elevation_ka1.png"
    fig.savefig(out, dpi=130)
    print(f"[written] {out}")
    print(f"|eta| range: [{eta_amp.min():.4f}, {eta_amp.max():.4f}] m")


if __name__ == "__main__":
    main()
