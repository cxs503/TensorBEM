#!/usr/bin/env python3
"""Generate report figures for BEM-PEKERIS-WAVEGUIDE (m30778).

Figures:
  fig1_dispersion.png   : dispersion diagram k_r/k1 vs f (fine sweep, all modes).
  fig2_routes.png       : route agreement at f=400 Hz (exact vs analytic vs FD).
  fig3_convergence.png  : FD worst rel_err vs n_nodes (log-log, 2nd-order check).
  fig4_modes.png        : vertical modal shapes psi(z)=sin(k_z z), first 5 modes @400 Hz.

All numbers are computed (no hand-typed values); the dispersion sweep uses the
module's analytic route, the route comparison and convergence read results.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_solver  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

repo_root = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(repo_root, "src"))
from tensorbem.pekeris_acoustics import PekerisCase, analytic_roots, FDVerticalSolver  # noqa: E402

H, c1, c2, rho1, rho2 = 100.0, 1500.0, 1600.0, 1000.0, 1800.0
case = PekerisCase(depth_m=H, c_water_m_s=c1, c_bottom_m_s=c2,
                   rho_water_kg_m3=rho1, rho_bottom_kg_m3=rho2)


def fig1_dispersion() -> None:
    """Dispersion diagram: k_r/k1 vs f for every trapped mode (fine sweep)."""
    fs = np.linspace(10.0, 500.0, 90)
    # collect per-mode traces: mode m is traced while it exists
    traces: dict[int, list[tuple[float, float]]] = {}
    for f in fs:
        krs = analytic_roots(case, float(f), n_scan=6000)
        k1 = case.k1(float(f))
        for m, kr in enumerate(reversed(krs)):  # krs is descending; reverse -> ascending mode order
            traces.setdefault(m, []).append((float(f), kr / k1))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for m in sorted(traces):
        pts = sorted(traces[m])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", lw=1.6,
                label=f"mode {m+1}" if m < 6 else None)
    ax.axhline(c1 / c2, color="k", ls=":", lw=1.0,
               label=f"cutoff k2/k1 = c1/c2 = {c1/c2:.4f}")
    ax.set_xlabel("frequency f [Hz]")
    ax.set_ylabel(r"$k_r/k_1$ (dimensionless modal wavenumber)")
    ax.set_title("Pekeris two-layer waveguide dispersion (H=100 m, c1=1500, c2=1600 m/s)\n"
                 "pressure-release surface; analytic route vs exact dispersion relation")
    ax.set_ylim(0.93, 1.001)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_dispersion.png"), dpi=68)
    plt.close(fig)


def fig2_routes() -> None:
    """Route agreement at f=400 Hz: exact (ref) vs analytic vs FD, per mode."""
    with open(os.path.join(HERE, "results.json")) as fh:
        res = json.load(fh)
    blk = res["frequencies"]["400"]
    modes = blk["modes"]
    x = np.arange(1, len(modes) + 1)
    ref = [m["ref_kr_over_k1"] for m in modes]
    ana = [m["analytic_kr_over_k1"] for m in modes]
    fd = [m["fd_kr_over_k1"] for m in modes]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(x, ref, "o-", color="tab:blue", lw=1.6, ms=5, label="exact (independent ref)")
    ax1.plot(x, ana, "s--", color="tab:red", lw=1.2, ms=4, label="module analytic route")
    ax1.plot(x, fd, "^:", color="tab:green", lw=1.2, ms=5, label="module FD route (n=800)")
    ax1.set_ylabel(r"$k_r/k_1$")
    ax1.set_title("Route agreement, f=400 Hz (19 trapped modes)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    # zoom on the deviation of the FD route (analytic is at machine precision)
    dev_fd = [(d - r) * 1e6 for d, r in zip(fd, ref)]
    dev_ana = [(a - r) * 1e6 for a, r in zip(ana, ref)]
    ax2.plot(x, dev_ana, "s-", color="tab:red", ms=4, label="analytic - exact")
    ax2.plot(x, dev_fd, "^-", color="tab:green", ms=4, label="FD - exact")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("mode number")
    ax2.set_ylabel(r"deviation $\times 10^{6}$")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_routes.png"), dpi=68)
    plt.close(fig)


def fig3_convergence() -> None:
    """FD worst rel_err vs n_nodes (log-log); expect slope ~2 (2nd order)."""
    with open(os.path.join(HERE, "results.json")) as fh:
        res = json.load(fh)
    conv = res["convergence_fd_vs_nnodes"]
    nn = np.array(conv["n_nodes"], dtype=float)
    err = np.array(conv["worst_rel_err_fd"], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(nn, err, "o-", color="tab:green", lw=1.6, ms=6, label="FD worst rel_err")
    # reference 2nd-order line through the first point
    ax.loglog(nn, err[0] * (nn / nn[0]) ** -2, "k--", lw=1.0, label=r"2nd-order ref $\propto n^{-2}$")
    ax.axhline(0.02, color="tab:red", ls=":", lw=1.2, label="rel_tol = 0.02")
    ax.set_xlabel("FD grid nodes n_nodes")
    ax.set_ylabel("worst rel. error vs exact (f=400 Hz)")
    ax.set_title("FD route convergence (independent discretisation)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_convergence.png"), dpi=68)
    plt.close(fig)


def fig4_modes() -> None:
    """Vertical modal shapes psi(z)=sin(k_z z) for the first 5 modes at f=400 Hz."""
    f = 400.0
    krs = analytic_roots(case, f, n_scan=6000)  # descending k_r -> ascending mode
    k1 = case.k1(f)
    krs_asc = list(reversed(krs))  # mode 1 first
    z = np.linspace(0.0, H, 400)
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, kr in enumerate(krs_asc[:5]):
        kz = math.sqrt(max(k1 * k1 - kr * kr, 0.0))
        psi = np.sin(kz * z)
        # normalise to unit peak for display
        psi = psi / max(np.max(np.abs(psi)), 1e-30)
        ax.plot(z, psi + m * 0.0, "-", lw=1.5, label=f"mode {m+1}  (k_r/k1={kr/k1:.5f})")
    ax.set_xlabel("depth z [m]  (0 = surface, 100 = bottom)")
    ax.set_ylabel(r"$\psi(z)=\sin(k_z z)$ (peak-normalised)")
    ax.set_title("Vertical modal shapes, f=400 Hz (pressure-release surface)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig4_modes.png"), dpi=68)
    plt.close(fig)


if __name__ == "__main__":
    fig1_dispersion()
    print("wrote fig1_dispersion.png")
    fig2_routes()
    print("wrote fig2_routes.png")
    fig3_convergence()
    print("wrote fig3_convergence.png")
    fig4_modes()
    print("wrote fig4_modes.png")
