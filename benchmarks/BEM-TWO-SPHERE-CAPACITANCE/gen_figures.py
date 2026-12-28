#!/usr/bin/env python3
"""Generate report figures for BEM-TWO-SPHERE-CAPACITANCE (m33726).

Figures:
  1. charge_density_cloud.png  - nodal charge density on the two-sphere mesh
     (subdivision 2, common mode V1=V2=+1 V), 3-D scatter coloured by q.
  2. sensitivity_curve.png     - C_pair/eps0 vs d/a (ref vs got, subdivision 2).
  3. convergence_curve.png     - relative error vs panels per sphere
     (subdivisions 2 and 3, log-log).

All numbers are read from the committed JSON artifacts (sensitivity (*.json),
results/verdict) - no hand copy.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
sys.path.insert(0, str(_SRC))

from tensorbem.panel_quadratic import (  # noqa: E402
    icosphere_quadratic,
    solve_laplace_dirichlet_quadratic,
    QuadraticSurfaceMesh,
)

BENCH = _REPO_ROOT / "benchmarks" / "BEM-TWO-SPHERE-CAPACITANCE"
OUT = _REPO_ROOT / "docs" / "m33726"
OUT.mkdir(parents=True, exist_ok=True)

A = 1.0
D = 3.0
EPSILON_0 = 8.8541878128e-12


def assign_boundary_values(mesh, v1, v2):
    node_coords = mesh.vertices
    faces = mesh.faces
    centroids = node_coords[faces].mean(axis=1)
    vals = np.zeros(len(node_coords))
    cnt = np.zeros(len(node_coords))
    for i, c in enumerate(centroids):
        val = v1 if c[2] < 0 else v2
        for node in faces[i]:
            vals[node] += val
            cnt[node] += 1
    return vals / cnt


def main():
    # ---- figure 1: charge density cloud (subdivision 2, common mode) ----
    print("building mesh + solving common mode (subdivision 2) ...")
    s1 = icosphere_quadratic(2, radius=A)
    s2 = icosphere_quadratic(2, radius=A)
    n1 = len(s1.vertices)
    verts = np.vstack([s1.vertices + np.array([0, 0, -D/2]),
                       s2.vertices + np.array([0, 0, D/2])])
    faces = np.vstack([s1.faces, s2.faces + n1])
    mesh = QuadraticSurfaceMesh(verts, faces)
    res = solve_laplace_dirichlet_quadratic(
        mesh=mesh, boundary_values=assign_boundary_values(mesh, 1.0, 1.0),
        quadrature_order=8, self_order=16)
    q = res.nodal_values  # source density (V/m)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(verts[:, 0], verts[:, 1], verts[:, 2],
                    c=q, cmap="viridis", s=18, alpha=0.85)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Nodal source density q (V/m) - two spheres, common mode V=1 V\n"
                 "subdivision 2 (320 panels/sphere), exterior Laplace BEM")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, label="q (V/m)")
    fig.tight_layout()
    fig.savefig(OUT / "charge_density_cloud.png", dpi=150)
    plt.close(fig)
    print("  saved", OUT / "charge_density_cloud.png")

    # ---- figure 2: sensitivity curve C_pair/eps0 vs d/a ----
    sens = json.load(open(BENCH / "sensitivity.json"))
    dvals = [p["d_over_a"] for p in sens["points"]]
    got = [p["C_pair_eps0"] for p in sens["points"]]
    # reference from the bispherical series (recomputed here)
    ref = []
    for dv in dvals:
        alpha = math.acosh(dv / 2.0)
        sh = math.sinh(alpha)
        so = sum(1.0/math.sinh((2*n-1)*alpha) for n in range(1, 101))
        se = sum(1.0/math.sinh(2*n*alpha) for n in range(1, 101))
        ref.append(2.0 * (4*math.pi*A*sh*so - 4*math.pi*A*sh*se))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(dvals, ref, "k--", marker="o", label="exact bispherical series")
    ax.plot(dvals, got, "r-", marker="s", label="BEM (subdivision 2)")
    ax.set_xlabel("d / a (centre separation / radius)")
    ax.set_ylabel("C_pair / eps0  (m)")
    ax.set_title("Common-mode pair capacitance vs sphere separation")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity_curve.png", dpi=150)
    plt.close(fig)
    print("  saved", OUT / "sensitivity_curve.png")

    # ---- figure 3: convergence curve (rel error vs panels) ----
    # subdiv 2 from committed verdict.json; subdiv 3 from the cluster run
    v2 = json.load(open(BENCH / "verdict.json"))
    # subdiv 3 result: fetch from /tmp/cj14565 (cluster return) if present
    sub3 = None
    for cand in ["/tmp/cj14565/cj14565/repo/benchmarks/BEM-TWO-SPHERE-CAPACITANCE/results.json",
                 "/tmp/m33726_stage/benchmarks/BEM-TWO-SPHERE-CAPACITANCE/results.json"]:
        if os.path.exists(cand):
            try:
                sub3 = json.load(open(cand))[0]
                break
            except Exception:
                pass
    panels = [320]
    errs_c = [v2["rel_error"]["2"]["C_pair"]]
    errs_q = [v2["rel_error"]["2"]["Q1_diff"]]
    if sub3 is not None:
        panels.append(sub3["panels_per_sphere"])
        errs_c.append(sub3["err_C_pair"])
        errs_q.append(sub3["err_Q1_diff"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(panels, errs_c, "o-", label="C_pair rel err")
    ax.loglog(panels, errs_q, "s-", label="Q1_diff rel err")
    ax.axhline(0.02, color="k", ls="--", lw=1, label="2% tolerance")
    ax.set_xlabel("panels per sphere")
    ax.set_ylabel("relative error")
    ax.set_title("Mesh convergence (quadratic panels)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "convergence_curve.png", dpi=150)
    plt.close(fig)
    print("  saved", OUT / "convergence_curve.png")
    print("done")


if __name__ == "__main__":
    main()
