#!/usr/bin/env python3
"""Generate report figures for BEM-HULME-HEMISPHERE-RAD-DIFF.

Figures (written next to this script):
  fig_comparison.png  - BEM vs Hulme (1982) multipole for A11, A33, B11, B33,
                        X1, X3 across ka (data: results.json, zero hand-copy).
  fig_rel_error.png   - relative error (%) vs ka for all six quantities with
                        the predeclared 5% tolerance line.
  fig_field_ka10.png  - Re(total potential) on the hemisphere surface at
                        ka=1.0, head-on diffraction (solved on the fly).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.free_surface_solver3d import (  # noqa: E402
    assemble_free_surface_operators_3d,
    solve_diffraction_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh  # noqa: E402

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
QUANTITIES = ("A11", "A33", "B11", "B33", "X1", "X3")
QTY_LABEL = {
    "A11": r"$A_{11}/(\rho\nabla)$  (surge added mass)",
    "A33": r"$A_{33}/(\rho\nabla)$  (heave added mass)",
    "B11": r"$B_{11}/(\rho\nabla\omega)$  (surge damping)",
    "B33": r"$B_{33}/(\rho\nabla\omega)$  (heave damping)",
    "X1": r"$|X_1|/(\rho g a^2)$  (surge excitation)",
    "X3": r"$|X_3|/(\rho g a^2)$  (heave excitation)",
}


def load_rows():
    with open(HERE / "results.json") as f:
        data = json.load(f)
    return data["rows"]


def fig_comparison(rows):
    ka = [r["ka"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.4))
    for ax, q in zip(axes.ravel(), QUANTITIES):
        got = [r["got"][q] for r in rows]
        ref = [r["ref"][q] for r in rows]
        ax.plot(ka, ref, "o-", color="tab:blue", label="Hulme (1982) multipole (ref)")
        ax.plot(ka, got, "s--", color="tab:red", label="TensorBEM (1024 panels)")
        ax.set_xlabel("ka")
        ax.set_title(QTY_LABEL[q], fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Floating hemisphere radiation + head-on diffraction vs Hulme (1982)\n"
        "deep water, a = 1 m, rho = 1025 kg/m$^3$, g = 9.80665 m/s$^2$, "
        "exp(-i$\\omega$t), unit velocity amplitude",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(HERE / "fig_comparison.png", dpi=72)
    plt.close(fig)


def fig_rel_error(rows):
    ka = [r["ka"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for q in QUANTITIES:
        err = [100.0 * r["rel_error"][q] for r in rows]
        ax.plot(ka, err, "o-", label=q)
    ax.axhline(5.0, color="k", ls=":", lw=1.5, label="tolerance 5%")
    ax.set_yscale("log")
    ax.set_xlabel("ka")
    ax.set_ylabel("relative error vs Hulme (%)")
    ax.set_title("BEM vs Hulme (1982): relative error by quantity (log scale)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_rel_error.png", dpi=72)
    plt.close(fig)


def fig_field(ka=1.0):
    mesh = hemisphere_hull_mesh(subdivisions=4, radius=RADIUS)
    nu = ka / RADIUS
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    diff = solve_diffraction_3d(
        mesh=mesh, nu=nu, amplitude=1.0, wave_angle=0.0,
        density=DENSITY, gravity=GRAVITY, operators=ops,
    )
    phi = diff.total_potential
    vals = phi.real
    vmin, vmax = float(vals.min()), float(vals.max())

    verts = [mesh.vertices[mesh.faces[i]] for i in range(len(mesh.faces))]
    colors = plt.cm.coolwarm((vals - vmin) / (vmax - vmin))

    fig = plt.figure(figsize=(5.2, 4.4))
    ax = fig.add_subplot(projection="3d")
    poly = Poly3DCollection(verts, facecolors=colors, edgecolors="none", alpha=0.95)
    ax.add_collection3d(poly)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_zlim(-1.1, 0.15)
    ax.set_box_aspect((1, 1, 0.6))
    ax.set_xlabel("x/a")
    ax.set_ylabel("y/a")
    ax.set_zlabel("z/a")
    ax.set_title(
        f"Re($\\phi_{{total}}$) on the hemisphere, ka={ka}, head-on diffraction\n"
        f"(incident wave from -x; a = 1 m, amplitude 1.0)",
        fontsize=10,
    )
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin, vmax))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.8, label="Re(phi_total)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_field_ka10.png", dpi=72)
    plt.close(fig)


if __name__ == "__main__":
    rows = load_rows()
    fig_comparison(rows)
    fig_rel_error(rows)
    fig_field(ka=1.0)
    print("figures written to", HERE)
