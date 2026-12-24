#!/usr/bin/env python3
"""Generate report figures for BEM-2D-CYL-VORTEX (resumable).

Stage 1 (solve): solve the 1024-panel exterior Neumann BEM, evaluate the total
velocity field on a grid, cache to field_cache.npz.  (~90 s)
Stage 2 (plot):  load the cache and write fig_field.png + fig_probe_compare.png.
If field_cache.npz already exists the solve is skipped, so a re-run after a
timeout is cheap.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.solver import (  # noqa: E402
    evaluate_exterior_field,
    solve_laplace_exterior_neumann,
)

A = 1.0
D = 3.0
GAMMA = 1.0
PANELS = 1024
NX = NY = 130
CACHE = HERE / "field_cache.npz"


def vortex_velocity(points, gamma, xi, yi):
    pts = np.asarray(points, dtype=float)
    dx = pts[:, 0] - xi
    dy = pts[:, 1] - yi
    r2 = dx * dx + dy * dy
    u = -gamma * dy / (2.0 * math.pi * r2)
    v = gamma * dx / (2.0 * math.pi * r2)
    return np.column_stack((u, v))


def closed_form_velocity(points):
    """Corrected two-vortex Milne-Thomson image system."""
    return vortex_velocity(points, GAMMA, D, 0.0) + vortex_velocity(
        points, -GAMMA, A * A / D, 0.0
    )


def build_grid():
    xs = np.linspace(-4.5, 4.5, NX)
    ys = np.linspace(-4.5, 4.5, NY)
    X, Y = np.meshgrid(xs, ys)
    grid = np.column_stack((X.ravel(), Y.ravel()))
    rr = np.hypot(grid[:, 0], grid[:, 1])
    keep = (rr > A * 1.02) & (np.hypot(grid[:, 0] - D, grid[:, 1]) > 0.15)
    return xs, ys, X, Y, grid, keep


def solve_and_cache():
    mesh = regular_polygon(PANELS, A)
    centers = mesh.centers
    r = np.hypot(centers[:, 0], centers[:, 1])
    r_hat = centers / r[:, None]
    vort = vortex_velocity(centers, GAMMA, D, 0.0)
    q_e = np.sum(vort * r_hat, axis=1)
    t0 = time.perf_counter()
    result = solve_laplace_exterior_neumann(mesh, q_e)
    print(f"solve done in {time.perf_counter() - t0:.1f}s", flush=True)

    xs, ys, X, Y, grid, keep = build_grid()
    g = grid[keep]
    t0 = time.perf_counter()
    field = evaluate_exterior_field(mesh, result, g)
    bem_total = vortex_velocity(g, GAMMA, D, 0.0) + field.gradient \
        + vortex_velocity(g, -GAMMA, 0.0, 0.0)
    cf_total = closed_form_velocity(g)
    print(f"grid eval done in {time.perf_counter() - t0:.1f}s", flush=True)
    np.savez(CACHE, grid=g, bem_total=bem_total, cf_total=cf_total,
             nx=NX, ny=NY, xs=xs, ys=ys, keep=keep)
    print("field cached", flush=True)


def to2d(vals, keep, nx, ny):
    out = np.full((ny, nx), np.nan)
    out.ravel()[np.where(keep)[0]] = vals
    return out.T  # (nx, ny)


def plot(xs, ys, X, Y, keep, nx, ny, bem_total, cf_total):
    case = json.loads((HERE / "case.json").read_text())
    ref = [float(r["value"]) for r in case["ref"]]
    results = json.loads((HERE / "results.json").read_text())
    ladder = results["ladder"]
    got = ladder[-1]["absV"]

    bem_abs2d = to2d(np.linalg.norm(bem_total, axis=1), keep, nx, ny)
    cf_abs2d = to2d(np.linalg.norm(cf_total, axis=1), keep, nx, ny)

    # ---- Figure 1: |V| field, BEM vs closed form ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    common = dict(cmap="viridis", vmin=0.0, vmax=0.30)
    cs0 = axes[0].contourf(X, Y, bem_abs2d, levels=28, **common)
    axes[0].set_title(f"BEM total |V| ({PANELS} panels)")
    fig.colorbar(cs0, ax=axes[0], label="|V| (m/s)")
    cs1 = axes[1].contourf(X, Y, cf_abs2d, levels=28, **common)
    axes[1].set_title("Milne-Thomson two-vortex closed form")
    fig.colorbar(cs1, ax=axes[1], label="|V| (m/s)")
    theta = np.linspace(0, 2 * math.pi, 200)
    for ax in axes:
        ax.plot(A * np.cos(theta), A * np.sin(theta), "w-", lw=1.5)
        ax.plot([D], [0.0], "w*", ms=12, mec="k")
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(
        "2-D cylinder (a=1) + external vortex (Gamma=1 at d=3): BEM vs "
        "corrected two-vortex image system",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(HERE / "fig_field.png", dpi=130)
    plt.close(fig)

    # ---- Figure 2: probe comparison + convergence ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [f"P{i+1}\n{case['params']['probe_points'][i]}" for i in range(4)]
    x = np.arange(4)
    w = 0.38
    axes[0].bar(x - w / 2, ref, w, label="closed form (ref)", color="tab:blue")
    axes[0].bar(x + w / 2, got, w, label=f"BEM ({PANELS} panels)", color="tab:red")
    for i in range(4):
        rel = abs(got[i] - ref[i]) / ref[i]
        axes[0].text(x[i] + w / 2, got[i] * 1.15, f"{rel:.1e}",
                     ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("|V| (m/s)")
    axes[0].set_title("Probe-point |V|: BEM vs corrected closed form")
    axes[0].legend()
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.3)

    panels = [row["panels"] for row in ladder]
    worst = [row["worst_rel_error"] for row in ladder]
    axes[1].loglog(panels, worst, "o-", color="tab:green")
    for p, e in zip(panels, worst):
        axes[1].annotate(f"{e:.1e}", (p, e), textcoords="offset points",
                         xytext=(6, 4), fontsize=8)
    axes[1].axhline(0.02, color="r", ls="--", label="2% tolerance")
    axes[1].set_xlabel("panels")
    axes[1].set_ylabel("worst rel error in |V|")
    axes[1].set_title("Convergence (order ~2.0)")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_probe_compare.png", dpi=130)
    plt.close(fig)
    print("figures written: fig_field.png fig_probe_compare.png", flush=True)


def main():
    if not CACHE.exists():
        solve_and_cache()
    c = np.load(CACHE)
    xs, ys = c["xs"], c["ys"]
    X, Y = np.meshgrid(xs, ys)
    plot(xs, ys, X, Y, c["keep"], int(c["nx"]), int(c["ny"]),
         c["bem_total"], c["cf_total"])


if __name__ == "__main__":
    main()
