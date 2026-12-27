#!/usr/bin/env python3
"""Generate report figures for BEM-CONCENTRIC-SPHERE-CAP.

Figure 1 (fig_potential_profile.png): BEM gap potential vs the exact radial
profile V(r) = V*a*(b/r - 1)/(b - a), evaluated at the sub=3 level
(1280 panels/surface; rel error 5.5e-7, visually indistinguishable from the
exact curve).

Figure 2 (fig_convergence.png): relative error of the capacitance C vs the
closed form over the four-level icosphere ladder, with the 1% tolerance line.

All numbers are read from results.json (zero hand copy); the profile figure
re-solves the sub=3 level (17 s) to obtain the density field.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run import (  # noqa: E402
    evaluate_gap_potential,
    exact_potential,
    solve_gap_single_layer,
)
from tensorbem.geometry3d import icosphere  # noqa: E402


def main() -> int:
    with open(os.path.join(HERE, "results.json")) as fh:
        results = json.load(fh)
    a = float(results["params"]["a_m"])
    b = float(results["params"]["b_m"])
    V = float(results["params"]["V_V"])

    # ---- Figure 1: potential profile (sub=3 level) -----------------------
    sub = 3
    inner = icosphere(sub, radius=a)
    outer = icosphere(sub, radius=b)
    _, sigma, _ = solve_gap_single_layer(inner, outer, a, b, V, 8)
    rs = np.linspace(a + 0.02 * (b - a), b - 0.02 * (b - a), 40)
    probe = np.column_stack([np.zeros_like(rs), np.zeros_like(rs), rs])
    V_bem = evaluate_gap_potential(inner, outer, sigma, a, b, probe, 8)
    V_exact = np.array([exact_potential(float(r), a, b, V) for r in rs])

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(rs * 1e3, V_exact, "k-", lw=2,
            label="exact $V(r)=Va(b/r-1)/(b-a)$")
    ax.plot(rs * 1e3, V_bem, "ro", ms=4,
            label=f"BEM sub={sub} (1280 panels/surface)")
    ax.set_xlabel("r (mm)")
    ax.set_ylabel("potential (V)")
    ax.set_title("Spherical capacitor: gap potential, BEM vs exact")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_potential_profile.png"), dpi=150)
    plt.close(fig)

    # ---- Figure 2: convergence -------------------------------------------
    levels = results["levels"]
    panels = [lvl["total_panels"] // 2 for lvl in levels]
    errs = [lvl["rel_error"]["C"] for lvl in levels]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.loglog(panels, errs, "b-o", lw=2, label="rel. error of C")
    ax.axhline(0.01, color="r", ls="--", lw=1.5, label="rel_tol = 1%")
    ax.set_xlabel("panels per sphere (icosphere)")
    ax.set_ylabel("rel. error of C vs closed form")
    ax.set_title("Capacitance convergence, BEM-CONCENTRIC-SPHERE-CAP")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_convergence.png"), dpi=150)
    plt.close(fig)

    print("wrote fig_potential_profile.png and fig_convergence.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
