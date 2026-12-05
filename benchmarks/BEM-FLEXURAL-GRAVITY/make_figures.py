#!/usr/bin/env python3
"""Generate comparison figures for the BEM-FLEXURAL-GRAVITY benchmark.

Figures (written to ``benchmarks/BEM-FLEXURAL-GRAVITY/figures/``):

1. ``dispersion_comparison.png`` -- BEM omega vs Fox-Squire closed-form omega
   at the four wavenumbers (log-log), with the 1% band.
2. ``convergence.png`` -- omega relative error vs panels per wavelength
   (log-log, one line per wavenumber), showing the O(h^2) constant-panel trend.
3. ``depth_factor_field.png`` -- BEM free-surface flux ``q = dphi/dz`` vs the
   exact ``cos(k x)`` mode on one period cell (field-level evidence).

All numbers are read from ``results.json`` (zero hand-copy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"


def main() -> int:
    results = json.loads((HERE / "results.json").read_text())
    rows = results["rows"]
    conv = results["convergence"]
    ks = [r["k_rad_m"] for r in rows]
    omega_ref = [r["omega_ref_rad_s"] for r in rows]
    omega_bem = [r["omega_bem_rad_s"] for r in rows]
    rel = [r["rel_error"] for r in rows]
    tol = float(results["tolerance"]["rel_tol"])

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. dispersion comparison ----
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ks, omega_ref, "ko-", lw=1.5, ms=7, label="Fox-Squire closed form")
    ax.loglog(ks, omega_bem, "bs--", lw=1.5, ms=7, label="BEM (strip depth factor)")
    for k, o, e in zip(ks, omega_bem, rel):
        ax.annotate(f"{e:.1e}", (k, o), textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax.set_xlabel("Wavenumber $k$ (rad/m)", fontsize=12)
    ax.set_ylabel("$\\omega$ (rad/s)", fontsize=12)
    ax.set_title("Flexural-gravity dispersion: BEM vs closed form", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dispersion_comparison.png", dpi=150)
    plt.close(fig)

    # ---- 2. convergence ----
    fig, ax = plt.subplots(figsize=(7, 5))
    ppws = [c["panels_per_wavelength"] for c in conv["k0.05"]]
    for k in ks:
        key = f"k{k}"
        errs = [c["omega_rel_error"] for c in conv[key]]
        ax.loglog(ppws, errs, "o-", lw=1.5, label=f"$k$ = {k} rad/m")
    ax.axhline(tol, color="r", ls="--", lw=1, label=f"tolerance {tol:.0%}")
    ax.set_xlabel("Panels per wavelength", fontsize=12)
    ax.set_ylabel("$|\\omega_{BEM}/\\omega_{ref}-1|$", fontsize=12)
    ax.set_title("BEM depth-factor convergence (constant panels)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "convergence.png", dpi=150)
    plt.close(fig)

    # ---- 3. depth-factor field (re-run one BEM solve for the field) ----
    import sys
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from tensorbem.ice_mass_loading_dispersion import strip_bem_depth_factor
    from tensorbem.flexural_gravity import IcePlate

    p = results["params"]
    plate = IcePlate(
        thickness=p["h_ice_m"],
        young_modulus=p["E_Pa"],
        poisson_ratio=p["nu"],
        water_density=p["rho_w_kg_m3"],
        water_depth=p["H_m"],
        gravity=p["g_m_s2"],
    )
    k = ks[0]  # gravity-dominated probe
    sol = strip_bem_depth_factor(k, p["H_m"], panels_per_wavelength=64)
    x = sol.x_free_surface
    q = sol.q_free_surface
    phi = sol.phi_free_surface
    lam = sol.depth_factor_rq

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, phi, "k-", lw=2, label="prescribed $\\phi = \\cos(kx)$")
    ax.plot(x, q, "b--", lw=1.5, label="BEM flux $q = d\\phi/dz$")
    ax.plot(x, lam * phi, "r:", lw=1.5, label=f"$\\Lambda\\,\\phi$ ($\\Lambda$ = {lam:.5f})")
    ax.set_xlabel("$x$ (m)", fontsize=12)
    ax.set_ylabel("amplitude", fontsize=12)
    ax.set_title(f"Free-surface field on one period cell ($k$ = {k} rad/m)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "depth_factor_field.png", dpi=150)
    plt.close(fig)

    print(f"figures written to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
