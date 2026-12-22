#!/usr/bin/env python3
"""Generate report figures for BEM-CUBE-CAPACITANCE (m33590).

Figure 1: panel-convergence curve -- C/(4*pi*epsilon0*a) vs n (per-face
          subdivision), BEM values from results.json, the proposal's
          independent BEM check values, and the Reitan & Higgins (1973)
          literature reference line.
Figure 2: current-density (charge) map on the n=10 cube surface -- the
          single-layer density q is concentrated at the cube edges and
          corners, the sharp-edge stress test the benchmark is built on.

Writes TensorBEM/benchmarks/BEM-CUBE-CAPACITANCE/figures/*.png (base64 embedded in the
report by the caller).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from tensorbem.cp_galvanic import _planar_patch, _weld_and_triangulate  # noqa: E402
from tensorbem.geometry3d import TriangleMesh  # noqa: E402
from tensorbem.cathodic_protection import solve_cathodic_protection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
REF = 0.66067815409957


def cube_mesh(n: int, side: float = 1.0) -> TriangleMesh:
    h = 0.5 * side
    patches = [
        ("x_min", _planar_patch((-h, -h, -h), (0.0, side, 0.0), (0.0, 0.0, side), n, n, (-1.0, 0.0, 0.0))),
        ("x_max", _planar_patch((h, -h, -h), (0.0, side, 0.0), (0.0, 0.0, side), n, n, (1.0, 0.0, 0.0))),
        ("y_min", _planar_patch((-h, -h, -h), (side, 0.0, 0.0), (0.0, 0.0, side), n, n, (0.0, -1.0, 0.0))),
        ("y_max", _planar_patch((-h, h, -h), (side, 0.0, 0.0), (0.0, 0.0, side), n, n, (0.0, 1.0, 0.0))),
        ("z_min", _planar_patch((-h, -h, -h), (side, 0.0, 0.0), (0.0, side, 0.0), n, n, (0.0, 0.0, -1.0))),
        ("z_max", _planar_patch((-h, -h, h), (side, 0.0, 0.0), (0.0, side, 0.0), n, n, (0.0, 0.0, 1.0))),
    ]
    vertices, faces, _ = _weld_and_triangulate(patches)
    return TriangleMesh(vertices=vertices, faces=faces)


def main() -> int:
    os.makedirs(FIGDIR, exist_ok=True)
    results = json.load(open(os.path.join(HERE, "results.json")))

    # ---- Figure 1: convergence curve --------------------------------------
    ns = [l["n"] for l in results["levels"]]
    vals = [l["C_over_4pi_eps0_a"] for l in results["levels"]]
    # proposal's independent BEM check values (from case.json locator)
    prop_ns = [2, 4, 6, 8]
    prop_vals = [0.643181, 0.653304, 0.656284, 0.657646]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(REF, color="k", ls="--", lw=1.2,
               label=f"Reitan & Higgins (1973): {REF:.6f}")
    ax.plot(ns, vals, "o-", color="#1f77b4", lw=1.8, ms=7,
            label="TensorBEM (this run)")
    ax.plot(2, 0.643346, "o", color="#1f77b4", ms=7)  # n=2 from quick check
    ax.plot(2, 0.643181, "s", color="#d62728", ms=6,
            label="proposal independent BEM check")
    ax.plot(prop_ns, prop_vals, "s--", color="#d62728", lw=1.2, ms=6)
    ax.set_xlabel("per-face subdivision n (panels = 12 n$^2$)")
    ax.set_ylabel("C / (4$\\pi\\epsilon_0$ a)")
    ax.set_title("Isolated cube capacitance: panel convergence across sharp edges")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    # annotate finest-mesh error
    ax.annotate(f"n=10: {vals[-1]:.6f}\n({(vals[-1]-REF)/REF*100:+.3f}%)",
                xy=(ns[-1], vals[-1]), xytext=(ns[-1]-1.2, vals[-1]-0.0012),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "cube_capacitance_convergence.png"), dpi=150)
    plt.close(fig)

    # ---- Figure 2: current-density (charge) map on n=10 cube --------------
    mesh = cube_mesh(10)
    all_panels = np.arange(mesh.panel_count, dtype=np.int64)
    empty = np.array([], dtype=np.int64)
    result = solve_cathodic_protection(
        mesh, empty, empty, all_panels,
        protection_potential=1.0, anode_potential=1.0, conductivity=1.0,
    )
    j = result.current_density  # A/m^2 = q (sigma=1)
    c = mesh.centroids

    fig = plt.figure(figsize=(7.5, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=j, cmap="viridis",
                    s=14, alpha=0.95)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Current density on cube surface (n=10, 1200 panels)\n"
                 "charge concentrated at edges and corners")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("j$_n$ = $\\sigma$ q (A/m$^2$)")
    # equal aspect
    lim = 0.55
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "cube_charge_density_map.png"), dpi=150)
    plt.close(fig)

    print("figures written:", sorted(os.listdir(FIGDIR)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
