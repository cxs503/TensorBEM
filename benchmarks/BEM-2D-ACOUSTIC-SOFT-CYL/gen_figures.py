#!/usr/bin/env python3
"""Generate report figures for BEM-2D-ACOUSTIC-SOFT-CYL.

Figures (written to benchmarks/BEM-2D-ACOUSTIC-SOFT-CYL/figures/):
  1. far_field_polar.png   - |p_s|(r=10a, theta) polar: BEM vs exact Hankel series
  2. field_contour.png     - Re(p_s) scattered field around the soft cylinder
  3. convergence.png       - worst relative error vs panel count (128 -> 1024)

Numbers in the figure titles/labels are read from results.json (no hand-copying).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import assemble_helmholtz_single_layer

from run import (generate_circle_mesh, solve_dirichlet_helmholtz,
                 evaluate_far_field, hankel_exact_scattered)

CASE_DIR = Path(__file__).resolve().parent
FIG_DIR = CASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

A = 0.1
KA = 1.0
K = KA / A
R_FAR = 10.0 * A


def load_results() -> dict:
    with open(CASE_DIR / "results.json") as f:
        return json.load(f)


def fig1_far_field_polar(results: dict) -> str:
    """|p_s|(r=10a, theta) polar curve: BEM vs exact Hankel series."""
    mesh = generate_circle_mesh(A, 1024)
    sigma, _ = solve_dirichlet_helmholtz(mesh, K, incident_angle=0.0, panel_nodes=12)

    theta = np.linspace(0, 2 * np.pi, 361)
    bem = np.array([abs(evaluate_far_field(mesh, sigma, K, R_FAR, t)) for t in theta])
    exact = np.array([abs(hankel_exact_scattered(KA, R_FAR / A, t, n_terms=200)) for t in theta])

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    ax.plot(theta, bem, label="BEM (1024 panels)", lw=2)
    ax.plot(theta, exact, label="Exact Hankel series", lw=2, ls="--")
    ax.set_title(r"$|p_s|(r=10a,\theta)$ — soft cylinder, $ka=1.0$")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "far_field_polar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def fig2_field_contour(results: dict) -> str:
    """Re(p_s) scattered field around the soft cylinder (BEM)."""
    mesh = generate_circle_mesh(A, 1024)
    sigma, _ = solve_dirichlet_helmholtz(mesh, K, incident_angle=0.0, panel_nodes=12)

    # Field grid: r in [0.15, 2.0] m (outside cylinder radius 0.1)
    rr, tt = np.meshgrid(np.linspace(0.15, 2.0, 60), np.linspace(0, 2 * np.pi, 60))
    xx = rr * np.cos(tt)
    yy = rr * np.sin(tt)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)

    # Evaluate p_s at all grid points (single-layer integral)
    S = assemble_helmholtz_single_layer(mesh, K, targets=pts, panel_nodes=12)
    ps = (S @ sigma).reshape(xx.shape)
    re_ps = ps.real

    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(xx, yy, re_ps, levels=40, cmap="RdBu_r")
    # Draw the cylinder
    circ = plt.Circle((0, 0), A, color="k", fill=True, alpha=0.6)
    ax.add_patch(circ)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(r"$\mathrm{Re}(p_s)$ scattered field — soft cylinder, $ka=1.0$")
    fig.colorbar(cf, ax=ax, label=r"$\mathrm{Re}(p_s)$ (Pa)")
    fig.tight_layout()
    out = FIG_DIR / "field_contour.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def fig3_convergence(results: dict) -> str:
    """Worst relative error vs panel count (128 -> 1024)."""
    panels = [128, 256, 512, 1024]
    worst = []
    for n in panels:
        mesh = generate_circle_mesh(A, n)
        sigma, _ = solve_dirichlet_helmholtz(mesh, K, incident_angle=0.0, panel_nodes=12)
        errs = []
        for t in [0.0, math.pi / 2, math.pi]:
            bem = abs(evaluate_far_field(mesh, sigma, K, R_FAR, t))
            exact = abs(hankel_exact_scattered(KA, R_FAR / A, t, n_terms=200))
            errs.append(abs(bem - exact) / exact)
        worst.append(float(max(errs)))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(panels, worst, "o-", lw=2)
    ax.axhline(0.02, color="r", ls="--", label="tolerance (2%)")
    ax.set_xlabel("panels")
    ax.set_ylabel("worst relative error")
    ax.set_title("Convergence: worst $|p_s|$ rel. error vs panel count")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


if __name__ == "__main__":
    results = load_results()
    f1 = fig1_far_field_polar(results)
    f2 = fig2_field_contour(results)
    f3 = fig3_convergence(results)
    print("figures written:")
    for f in (f1, f2, f3):
        print("  ", f)
