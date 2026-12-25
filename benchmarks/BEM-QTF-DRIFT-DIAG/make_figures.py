#!/usr/bin/env python3
"""Generate report figures for BEM-QTF-DRIFT-DIAG (m35219).

Reads results.json (from the cluster run) and produces:
  fig1_qtf_vs_ref.png   - BEM diagonal QTF vs MacCamy-Fuchs reference per ka
  fig2_convergence.png  - rel error vs panel count (mesh convergence)
  fig3_decomposition.png- surface / waterline term split vs reference
  fig4_field.png        - |Re phi| on the unrolled cylinder wall (small local solve)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

G = 9.80665
A = 1.0


def load_results():
    p = HERE / "results.json"
    return json.loads(p.read_text())


def fig1_qtf_vs_ref(study, out):
    primary = study["primary_level"]
    kas = []
    bem, ref = [], []
    for ka_str, blk in study["per_ka"].items():
        r = blk["levels"][primary]
        kas.append(r["ka"])
        bem.append(r["abs_T_xx"])
        ref.append(abs(blk["reference"]))
    kas = np.array(kas); bem = np.array(bem); ref = np.array(ref)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=130)
    x = np.arange(len(kas))
    ax.bar(x - 0.18, bem, width=0.36, label="BEM (this work)", color="#2b7bba")
    ax.bar(x + 0.18, ref, width=0.36, label="MacCamy-Fuchs closed form", color="#d95f02")
    for i, (b, r) in enumerate(zip(bem, ref)):
        ax.text(i - 0.18, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.18, r, f"{r:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i, max(b, r) * 1.12, f"{abs(b - r) / r:.1%}", ha="center",
                fontsize=8, color="green" if abs(b - r) / r <= 0.1 else "red")
    ax.set_xticks(x)
    ax.set_xticklabels([f"ka={k:.1f}" for k in kas])
    ax.set_ylabel(r"$|T_{xx}(ka,ka)|$  (per unit $\rho$, per $A^2$)")
    ax.set_title("Diagonal QTF (mean drift): BEM vs MacCamy-Fuchs")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig2_convergence(study, out):
    levels = [l for l in study["mesh_levels"]]
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=130)
    colors = {0.4: "#2b7bba", 0.6: "#d95f02", 0.8: "#7f7f7f"}
    for ka_str, blk in study["per_ka"].items():
        ka = float(ka_str)
        panels, errs = [], []
        for lvl in levels:
            r = blk["levels"][lvl]
            panels.append(r["panels"])
            errs.append(r["rel_error"])
        ax.plot(panels, errs, "o-", color=colors.get(ka, "k"), label=f"ka={ka}")
    ax.axhline(0.10, color="red", ls="--", lw=1, label="tolerance 10%")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("panel count")
    ax.set_ylabel("rel error (log)")
    ax.set_title("Mesh convergence of the diagonal QTF")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig3_decomposition(study, out):
    primary = study["primary_level"]
    kas, surf, wl, ref = [], [], [], []
    for ka_str, blk in study["per_ka"].items():
        r = blk["levels"][primary]
        kas.append(r["ka"])
        surf.append(r["surface_term"])
        wl.append(r["waterline_term"])
        ref.append(abs(blk["reference"]))
    kas = np.array(kas); surf = np.array(surf); wl = np.array(wl); ref = np.array(ref)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=130)
    x = np.arange(len(kas))
    ax.bar(x, surf, width=0.5, label="surface (quadratic pressure)", color="#2b7bba")
    ax.bar(x, wl, width=0.5, bottom=surf, label="waterline", color="#7fbcdf")
    ax.plot(x, ref, "k^--", lw=1.5, ms=8, label="MacCamy-Fuchs total")
    for i in range(len(kas)):
        ax.text(i, surf[i] + wl[i], f"{surf[i] + wl[i]:.3f}", ha="center",
                va="bottom", fontsize=8)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ka={k:.1f}" for k in kas])
    ax.set_ylabel(r"$T_{xx}$  (per unit $\rho$, per $A^2$)")
    ax.set_title("Term decomposition: surface + waterline vs reference")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig4_field(out, ka=0.4, n_theta=24, n_z=10):
    """|Re phi| on the unrolled cylinder wall from a small local solve."""
    from tensorbem.drift import bottom_mounted_cylinder_mesh
    from tensorbem.free_surface_solver3d import solve_diffraction_3d
    k = ka / A
    depth = 12.0 / k
    mesh = bottom_mounted_cylinder_mesh(A, depth, n_theta=n_theta, n_z=n_z)
    res = solve_diffraction_3d(mesh, k, wave_angle=0.0, amplitude=1.0)
    phi = np.asarray(res.total_potential, dtype=np.complex128)
    # Unroll: side panels only (first n_theta*n_z*2 triangles), map to (theta, z).
    faces = np.asarray(mesh.faces)
    verts = np.asarray(mesh.vertices)
    n_side = n_theta * n_z * 2
    side_faces = faces[:n_side]
    theta = np.zeros(n_side); z = np.zeros(n_side); val = np.zeros(n_side)
    for i, f in enumerate(side_faces):
        c = verts[f].mean(axis=0)
        theta[i] = math.atan2(c[1], c[0])
        z[i] = c[2]
        val[i] = abs(phi[i].real)
    order = np.lexsort((z, theta))
    theta, z, val = theta[order], z[order], val[order]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    sc = ax.scatter(theta, z, c=val, s=14, cmap="viridis")
    fig.colorbar(sc, ax=ax, label=r"$|\mathrm{Re}\,\phi|$  (unit amplitude)")
    ax.set_xlabel(r"$\theta$  (rad)")
    ax.set_ylabel(r"$z$  (m)")
    ax.set_title(f"Total-potential field on the cylinder wall, ka={ka}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    study = load_results()
    fig1_qtf_vs_ref(study, HERE / "fig1_qtf_vs_ref.png")
    fig2_convergence(study, HERE / "fig2_convergence.png")
    fig3_decomposition(study, HERE / "fig3_decomposition.png")
    fig4_field(HERE / "fig4_field.png")
    print("figures written to", HERE)


if __name__ == "__main__":
    main()
