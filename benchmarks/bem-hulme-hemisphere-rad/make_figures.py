#!/usr/bin/env python3
"""Generate the report figures for the T1 full-band validation.

Reads ``ka_range_validation.json`` (the single source of truth; zero hand-copy)
and writes three PNGs into ``figures/``:

  fig1_coefficients.png   A11/A33: BEM vs Hulme (R1) reference over ka in [0.05, 2.0]
  fig2_error.png          signed relative error of A11/A33 vs ka, with the 3 % gate
  fig3_reference_routes.png  four-route reference spread (R1..R4) for A11/A33
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


def main() -> None:
    d = json.loads((HERE / "ka_range_validation.json").read_text())
    rows = d["rows"]
    ka = np.array([r["ka"] for r in rows])
    a11_bem = np.array([r["A11_bem"] for r in rows])
    a33_bem = np.array([r["A33_bem"] for r in rows])
    a11_ref = np.array([r["reference"]["R1"]["A11"] for r in rows])
    a33_ref = np.array([r["reference"]["R1"]["A33"] for r in rows])
    e_a11 = np.array([r["rel_error_A11"] * 100.0 for r in rows])
    e_a33 = np.array([r["rel_error_A33"] * 100.0 for r in rows])
    sp_a11 = np.array([r["ref_spread_A11"] * 100.0 for r in rows])
    sp_a33 = np.array([r["ref_spread_A33"] * 100.0 for r in rows])

    # --- fig 1: coefficients ---
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, ref, lab, col in (
        (a11_bem, a11_ref, "A11 (surge)", "tab:blue"),
        (a33_bem, a33_ref, "A33 (heave)", "tab:red"),
    ):
        axi = ax[0] if "A11" in lab else ax[1]
        axi.plot(ka, ref, "o-", ms=3, lw=1.2, color="k", label="Hulme (1982) R1")
        axi.plot(ka, a, "s--", ms=3, lw=1.2, color=col, label="TensorBEM BEM")
        axi.set_xlabel("ka = k a")
        axi.set_ylabel(lab + " / (rho nabla)")
        axi.set_title(lab)
        axi.grid(alpha=0.3)
        axi.legend(fontsize=8)
    fig.suptitle("Floating hemisphere radiation added mass, full band ka in [0.05, 2.0]",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig1_coefficients.png", dpi=100)
    plt.close(fig)

    # --- fig 2: error ---
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(ka, e_a11, "o-", ms=3, lw=1.2, color="tab:blue", label="A11 rel. error")
    ax.plot(ka, e_a33, "s-", ms=3, lw=1.2, color="tab:red", label="A33 rel. error")
    ax.axhline(3.0, color="g", ls=":", lw=1.5, label="3 % gate (G1)")
    ax.axhline(-3.0, color="g", ls=":", lw=1.5)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("ka = k a")
    ax.set_ylabel("signed relative error vs Hulme (1982) R1  [%]")
    ax.set_title("BEM vs Hulme (1982): A11 / A33 relative error, full band")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_error.png", dpi=100)
    plt.close(fig)

    # --- fig 3: reference routes ---
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.semilogy(ka, sp_a11, "o-", ms=3, lw=1.2, color="tab:blue", label="A11 four-route spread")
    ax.semilogy(ka, sp_a33, "s-", ms=3, lw=1.2, color="tab:red", label="A33 four-route spread")
    ax.axhline(0.5, color="g", ls=":", lw=1.5, label="0.5 % gate (G3)")
    ax.set_xlabel("ka = k a")
    ax.set_ylabel("max pairwise relative spread among R1..R4  [%]")
    ax.set_title("Reference self-consistency: four independent routes (R1..R4)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_reference_routes.png", dpi=100)
    plt.close(fig)

    print("figures written to", FIG)
    for p in sorted(FIG.glob("*.png")):
        print("  ", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
