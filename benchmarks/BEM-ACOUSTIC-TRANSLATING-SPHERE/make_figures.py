#!/usr/bin/env python3
"""Generate report figures for BEM-ACOUSTIC-TRANSLATING-SPHERE (m33066)."""
import base64
import io
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE))

from tensorbem import acoustic3d as ac  # noqa: E402
from tensorbem.geometry3d import icosphere  # noqa: E402
from run import exact_phi, h1, h1_prime  # noqa: E402

A, C, RHO, U = 0.1, 1500.0, 1025.0, 1.0
results = json.loads((HERE / "results.json").read_text())


def h1c(x):
    return spherical_jn(1, x) + 1j * spherical_yn(1, x)


def fig1_surface_error():
    """Relative surface error map on the sphere (ka=1.0, 1280 panels)."""
    ka = 1.0
    mesh = icosphere(3, A)
    k = ka / A
    centroids = np.asarray(mesh.centroids)
    normals = np.asarray(mesh.normals)
    q = U * normals[:, 2]
    sol = ac.solve_exterior_neumann(mesh, k, q)
    r_c = np.linalg.norm(centroids, axis=1)
    theta_c = np.arccos(np.clip(centroids[:, 2] / r_c, -1, 1))
    phi_ex = exact_phi(r_c, theta_c, ka, A, U)
    rel = np.abs(sol.phi - phi_ex) / np.abs(phi_ex)
    # cap the display at 5x the median for readability (report the true max in text)
    cap = min(5.0 * float(np.median(rel)), float(np.max(rel)))
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=65)
    sc = ax.scatter(centroids[:, 0], centroids[:, 2], c=np.clip(rel, 0, cap),
                    cmap="viridis", s=14, vmin=0, vmax=cap)
    ax.set_aspect("equal")
    ax.set_xlabel("x / a")
    ax.set_ylabel("z / a")
    ax.set_title(f"Relative surface error |phi_BEM-phi_ex|/|phi_ex|\nka={ka}, 1280 panels (L2={np.linalg.norm(sol.phi-phi_ex)/np.linalg.norm(phi_ex)*100:.2f}%)")
    fig.colorbar(sc, ax=ax, label="rel. error (capped)")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def fig2_directivity():
    """Directivity |phi(r,theta)|/peak vs theta at r=5a, ka=1.0: BEM vs exact."""
    ka = 1.0
    R = 5.0
    mesh = icosphere(3, A)
    k = ka / A
    normals = np.asarray(mesh.normals)
    q = U * normals[:, 2]
    sol = ac.solve_exterior_neumann(mesh, k, q)
    th = np.linspace(0, math.pi, 181)
    pts = np.stack([R * A * np.sin(th), np.zeros_like(th), R * A * np.cos(th)], axis=1)
    phi_bem = ac.field_potential(mesh, k, sol.phi, sol.normal_velocity, pts)
    phi_ex = exact_phi(np.full_like(th, R * A), th, ka, A, U)
    peak = np.max(np.abs(phi_ex))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=75)
    ax.plot(np.degrees(th), np.abs(phi_ex) / peak, "k-", lw=2, label="exact dipole |cos(theta)|")
    ax.plot(np.degrees(th), np.abs(phi_bem) / peak, "r--", lw=1.5, label="BEM (1280 panels)")
    ax.axvline(90, color="gray", ls=":", lw=1)
    ax.text(92, 0.05, "equatorial node", fontsize=8, color="gray")
    ax.set_xlabel("theta (deg)")
    ax.set_ylabel("|phi| / peak")
    ax.set_title(f"Directivity at r=5a, ka={ka}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def fig3_convergence():
    """Mesh convergence: L2 and probe error vs panel count (log-log)."""
    conv = results["mesh_convergence"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=75)
    for cv in conv:
        ka = cv["ka"]
        ax.loglog([320, 1280], [cv["l2_sub2_320p"], cv["l2_sub3_1280p"]], "o-", label=f"ka={ka} surface L2")
        ax.loglog([320, 1280], [cv["probe_sub2"], cv["probe_sub3"]], "s--", alpha=0.6, label=f"ka={ka} worst probe")
    ax.axhline(0.02, color="red", ls=":", lw=1, label="tolerance 2%")
    ax.set_xlabel("panels")
    ax.set_ylabel("relative error")
    ax.set_title("Mesh convergence (order ~2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def fig4_probes():
    """Probe comparison at r=3a,5a,10a, ka=1.0: BEM vs exact (complex, re/im)."""
    ka = 1.0
    mesh = icosphere(3, A)
    k = ka / A
    normals = np.asarray(mesh.normals)
    q = U * normals[:, 2]
    sol = ac.solve_exterior_neumann(mesh, k, q)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=75)
    for ax, R in zip(axes, (3.0, 5.0, 10.0)):
        th = np.linspace(0, math.pi, 181)
        pts = np.stack([R * A * np.sin(th), np.zeros_like(th), R * A * np.cos(th)], axis=1)
        phi_bem = ac.field_potential(mesh, k, sol.phi, sol.normal_velocity, pts)
        phi_ex = exact_phi(np.full_like(th, R * A), th, ka, A, U)
        ax.plot(np.degrees(th), np.abs(phi_ex), "k-", lw=2, label="exact")
        ax.plot(np.degrees(th), np.abs(phi_bem), "r--", lw=1.5, label="BEM")
        ax.set_title(f"r={R:.0f}a")
        ax.set_xlabel("theta (deg)")
        ax.set_ylabel("|phi|/U (m)")
        ax.grid(alpha=0.3)
        if R == 3.0:
            ax.legend(fontsize=8)
    fig.suptitle(f"Probe field |phi|/U vs theta, ka={ka}, 1280 panels", y=1.02)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--fig", default="all", choices=["all", "fig1", "fig2", "fig3", "fig4"])
args = ap.parse_args()

figs = {
    "fig1": fig1_surface_error,
    "fig2": fig2_directivity,
    "fig3": fig3_convergence,
    "fig4": fig4_probes,
}
if args.fig == "all":
    selected = {f"fig{i}_{n}.png": fn for i, n, fn in
                [(1, "surface_error", fig1_surface_error), (2, "directivity", fig2_directivity),
                 (3, "convergence", fig3_convergence), (4, "probes", fig4_probes)]}
else:
    selected = {f"{args.fig}_{'surface_error' if args.fig=='fig1' else 'directivity' if args.fig=='fig2' else 'convergence' if args.fig=='fig3' else 'probes'}.png": figs[args.fig]}
out = {}
for name, fn in selected.items():
    data = fn()
    (HERE / name).write_bytes(data)
    out[name] = len(base64.b64encode(data))
    print(name, len(data), "bytes png,", out[name], "bytes b64")
