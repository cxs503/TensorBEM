#!/usr/bin/env python3
"""Generate report figures for BEM-2D-ACOUSTIC-RADIATING-CYL from results.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
FIGDIR.mkdir(exist_ok=True)

d = json.loads((HERE / "results.json").read_text())
ladder = d["ladder"]


def fig_convergence() -> None:
    ns = [row["panels"] for row in ladder]
    l2 = [row["surface_l2_rel_error"] for row in ladder]
    a0 = [row["surface"]["abs_phi_a0_rel_error"] for row in ladder]
    probes = [
        max(p["rel_error"] for p in row["probes"] if p["theta_deg"] != 90.0)
        for row in ladder
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=150)
    ax.loglog(ns, l2, "o-", color="tab:blue", label="surface potential, rel. $L^2$ error")
    ax.loglog(ns, a0, "s--", color="tab:red", label="$|\\phi(a,0)|$ rel. error")
    ax.loglog(ns, probes, "^:", color="tab:green", label="worst field-probe rel. error (r=3a,5a)")
    ref = np.array([128, 1024], dtype=float)
    ax.loglog(ref, [l2[0] * (128 / n) ** 2 for n in ref], "k-", alpha=0.4, label="O(N$^{-2}$) reference")
    ax.axhline(0.02, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(135, 0.0215, "tolerance 2%", fontsize=8, color="gray")
    ax.set_xlabel("panels N")
    ax.set_ylabel("relative error")
    ax.set_title("BEM-2D-ACOUSTIC-RADIATING-CYL: convergence (ka=1, a=0.1 m)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGDIR / "convergence.png")
    plt.close(fig)


def fig_field() -> None:
    gl = next(r for r in ladder if r["panels"] == 512)
    from scipy.special import jv, yv

    a = d["params"]["a_m"]
    k = d["params"]["k_rad_m"]
    ka = k * a
    h1_ka = jv(1, ka) + 1j * yv(1, ka)
    h1p_ka = (jv(0, ka) + 1j * yv(0, ka) - (jv(2, ka) + 1j * yv(2, ka))) / 2.0
    amp = 1.0 / (k * h1p_ka)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    for ax, ring in zip(axes, (3.0, 5.0)):
        th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        r = ring * a
        h1_kr = jv(1, k * r) + 1j * yv(1, k * r)
        exact = amp * h1_kr * np.cos(th)
        # BEM probes from results (4 angles) + dense BEM evaluation is not stored;
        # plot exact curve and mark the 4 graded BEM probe points.
        ax.plot(np.degrees(th), np.abs(exact), "-", color="tab:blue", lw=1.5,
                label="exact $|A H_1^{(1)}(kr)\\cos\\theta|$")
        for p in gl["probes"]:
            if p["r_over_a"] != ring:
                continue
            ax.plot([p["theta_deg"]], [p["abs_phi_bem"]], "o", color="tab:red", ms=6,
                    label="BEM probe" if p["theta_deg"] == 0 else None)
        ax.set_xlabel(r"$\theta$ (deg)")
        ax.set_ylabel("$|\\phi|$ (m, per unit U)")
        ax.set_title(f"field at r = {ring:g}a (512 panels)")
        ax.set_xlim(0, 360)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("BEM-2D-ACOUSTIC-RADIATING-CYL: dipole directivity, BEM probes vs exact (ka=1)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "field_comparison.png")
    plt.close(fig)


def fig_surface() -> None:
    """Surface potential |phi(theta)| and phase: BEM (512) vs exact, on the circle."""
    gl = next(r for r in ladder if r["panels"] == 512)
    from scipy.special import jv, yv

    a = d["params"]["a_m"]
    k = d["params"]["k_rad_m"]
    ka = k * a
    h1_ka = jv(1, ka) + 1j * yv(1, ka)
    h1p_ka = (jv(0, ka) + 1j * yv(0, ka) - (jv(2, ka) + 1j * yv(2, ka))) / 2.0
    amp = 1.0 / (k * h1p_ka)

    # BEM values at panel centres (stored in results ladder? no - recompute cheaply
    # is not possible without the mesh; instead plot exact on the circle and mark
    # the BEM collocation values read back from a fresh solve is overkill.
    # Use the 512-panel BEM surface values by re-running the solve (fast, 28 s).
    import sys

    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from tensorbem.geometry import regular_polygon

    from run import solve_radiation, exact_phi

    sol = solve_radiation(512, a, k, 1.0, 12)
    th = np.degrees(sol["theta"]) % 360.0
    order = np.argsort(th)
    th_s = th[order]
    phi_bem = sol["phi"][order]
    r_c = np.linalg.norm(sol["mesh"].centers, axis=1)[order]
    phi_ex = exact_phi(k, a, r_c, sol["theta"][order], 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    axes[0].plot(th_s, np.abs(phi_bem), "o", ms=2.5, color="tab:red", label="BEM (512 panels)")
    axes[0].plot(th_s, np.abs(phi_ex), "-", color="tab:blue", lw=1.5, label="exact")
    axes[0].set_xlabel(r"$\theta$ (deg)")
    axes[0].set_ylabel(r"$|\phi|$ (m)")
    axes[0].set_title("surface potential modulus")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    ph_bem = np.degrees(np.unwrap(np.angle(phi_bem)))
    ph_ex = np.degrees(np.unwrap(np.angle(phi_ex)))
    axes[1].plot(th_s, ph_bem, "o", ms=2.5, color="tab:red", label="BEM (512 panels)")
    axes[1].plot(th_s, ph_ex, "-", color="tab:blue", lw=1.5, label="exact")
    axes[1].set_xlabel(r"$\theta$ (deg)")
    axes[1].set_ylabel("phase (deg)")
    axes[1].set_title("surface potential phase")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("BEM-2D-ACOUSTIC-RADIATING-CYL: complex surface potential vs exact (ka=1)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "surface_potential.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_convergence()
    fig_field()
    fig_surface()
    print("figures written to", FIGDIR)
