#!/usr/bin/env python3
"""Generate report figures for BEM-OBLATE-SPHEROID-SPREADING.

Figure 1: surface current density j_n = sigma*q on the oblate spheroid
          (finest mesh, 1280 panels), 3-D surface coloured by j_n.
Figure 2: total spreading current vs panel count (log-log) against the
          Smythe closed form, with the relative-error convergence inset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from tensorbem.cathodic_protection import solve_cathodic_protection
from tensorbem.geometry3d import ellipsoid_mesh

SEMI_AXES = (1.0, 1.0, 0.3)
SIGMA = 3.5
POTENTIAL = -1.0
REF_I = -33.13823213851941


def solve_finest():
    mesh = ellipsoid_mesh(3, SEMI_AXES)
    n = mesh.panel_count
    res = solve_cathodic_protection(
        mesh,
        coated_panels=np.zeros(0, dtype=np.int64),
        damaged_panels=np.arange(n),
        anode_panels=np.zeros(0, dtype=np.int64),
        protection_potential=POTENTIAL,
        anode_potential=POTENTIAL,
        conductivity=SIGMA,
        quadrature_order=8,
    )
    return mesh, res


def fig1_surface_density(out_png: Path) -> None:
    mesh, res = solve_finest()
    jn = res.current_density  # A/m^2 at panel centroids
    verts = mesh.vertices
    faces = mesh.faces

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_subplot(projection="3d")
    # colour each triangle by the mean j_n of its three corner panels is not
    # available; use the panel centroid value mapped to the face via the
    # face->panel index (flat-faceted mesh: one triangle per panel).
    cmap = plt.get_cmap("coolwarm")
    jmin, jmax = float(jn.min()), float(jn.max())
    norm = (jn - jmin) / (jmax - jmin)
    colors = cmap(norm)
    for f, c in zip(faces, colors):
        tri = verts[f]
        ax.add_collection3d(
            Poly3DCollection(
                [tri], facecolors=[c], edgecolors="k", linewidths=0.15
            )
        )
    ax.set_box_aspect((1.0, 1.0, 0.35))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(
        "Surface current density j_n = sigma*q (A/m$^2$)\n"
        f"oblate spheroid 1 x 1 x 0.3 m, phi={POTENTIAL} V, 1280 panels"
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(jmin, jmax))
    fig.colorbar(sm, ax=ax, shrink=0.8, label="j_n (A/m$^2$)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png, "j_n range", jmin, jmax)


def fig2_convergence(results: dict, out_png: Path) -> None:
    levels = results["levels"]
    panels = np.array([lv["panels"] for lv in levels], dtype=float)
    cur = np.array([lv["current_A_surface"] for lv in levels], dtype=float)
    err = np.array([lv["rel_error_current"] for lv in levels])

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.loglog(panels, np.abs(cur), "o-", color="tab:blue", lw=2,
              label="BEM total current (surface route)")
    ax.axhline(abs(REF_I), color="tab:red", ls="--", lw=2,
               label=f"Smythe closed form |I| = {abs(REF_I):.4f} A")
    ax.set_xlabel("panels")
    ax.set_ylabel("|I| (A)")
    ax.set_title("Total spreading current vs mesh refinement")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax2 = ax.inset_axes([0.42, 0.42, 0.5, 0.45])
    ax2.loglog(panels, err, "s-", color="tab:green", lw=2)
    ax2.axhline(0.02, color="tab:red", ls=":", lw=1.5, label="tol 2%")
    ax2.set_xlabel("panels", fontsize=8)
    ax2.set_ylabel("rel. err", fontsize=8)
    ax2.tick_params(labelsize=8)
    ax2.set_title("relative error", fontsize=9)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)


def main() -> None:
    results = json.loads((_HERE / "results.json").read_text())
    fig1_surface_density(_HERE / "fig1_surface_density.png")
    fig2_convergence(results, _HERE / "fig2_convergence.png")


if __name__ == "__main__":
    main()
