#!/usr/bin/env python3
"""BEM-QTF-DRIFT-HIGHKA: figure generation (convergence + comparison).

Reads results.json (zero-hand-copy) and writes:
  fig_qtf_highka_convergence.png  -- off-diagonal |T_xx(ka=0.6,ka'=0.8)| error
                                    vs mesh level, 10% tolerance line, with the
                                    m30220 honest-FAIL reference points overlaid
                                    (nodal recovery on the old coarse ladder).
  fig_qtf_highka_bem_vs_closed.png -- BEM |T_xx| vs closed-form |T_xx| for every
                                    pair at every level (diagonal + off-diagonal).

Usage: PYTHONPATH=src python3 make_figure.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = json.loads((HERE / "results.json").read_text())

# m30220 honest-FAIL reference points (nodal recovery, old coarse ladder):
# (1,2) pair ka=(0.6,0.8): coarse(16,10)=22.46%, medium(24,14)=38.12%, r2a(32,10)=26.61%
M30220_POINTS = [
    (16, 10, 0.2246),
    (24, 14, 0.3812),
    (32, 10, 0.2661),
]


def main() -> None:
    levels = RESULTS["levels"]
    panels = [lv["panels"] for lv in levels]
    nz = [lv["n_z"] for lv in levels]
    off_err = [lv["offdiagonal_max_error"] for lv in levels]
    diag_err = [lv["diagonal_max_error"] for lv in levels]
    tol = RESULTS["rel_tol"]

    # ---- convergence figure -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(panels, off_err, "o-", color="#1f77b4", lw=2,
            label="off-diagonal |T$_{xx}$(ka=0.6, ka'=0.8)| (mls, this run)")
    ax.plot(panels, diag_err, "s--", color="#ff7f0e", lw=1.5,
            label="diagonal |T$_{xx}$| worst (mls, this run)")
    # m30220 reference points (nodal, old ladder) -- same (1,2) pair
    ax.plot([p for p, _, _ in M30220_POINTS],
            [e for _, _, e in M30220_POINTS], "x-", color="#d62728", lw=1,
            ms=8, label="m30220 (1,2) pair, nodal, old ladder (honest-FAIL)")
    ax.axhline(tol, color="k", ls="--", lw=1, label=f"tolerance {tol:.0%}")
    ax.set_xlabel("panels (n$_\\theta$ x n$_z$)")
    ax.set_ylabel("relative error |BEM - closed form| / |closed form|")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.0)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("BEM-QTF-DRIFT-HIGHKA: off-diagonal QTF convergence\n"
                 "(ka=(0.6,0.8), finer z-ladder, mls recovery)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_qtf_highka_convergence.png", dpi=150)
    plt.close(fig)

    # ---- BEM vs closed form comparison --------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    for lv in levels:
        for p in lv["pairs"]:
            marker = "o" if p["diagonal"] else "x"
            color = "#1f77b4" if lv["level"] == "fine" else (
                "#ff7f0e" if lv["level"] == "medium" else "#2ca02c")
            ax.scatter(p["ref_abs"], p["bem_abs"], marker=marker, color=color,
                       s=40, alpha=0.8,
                       label=f"{lv['level']} ({p['ka_i']:.1f},{p['ka_j']:.1f})"
                       if lv["level"] == "fine" and p["i"] == 0 and p["j"] == 1
                       else None)
    lim = (min(p["ref_abs"] for lv in levels for p in lv["pairs"]) * 0.95,
           max(p["ref_abs"] for lv in levels for p in lv["pairs"]) * 1.05)
    ax.plot(lim, lim, "k--", lw=1, label="y = x (exact)")
    ax.set_xlabel("closed-form |T$_{xx}$| (N/m$^2$)")
    ax.set_ylabel("BEM |T$_{xx}$| (N/m$^2$)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_title("BEM-QTF-DRIFT-HIGHKA: BEM vs MacCamy-Fuchs closed form\n"
                 "(all pairs, all mesh levels)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_qtf_highka_bem_vs_closed.png", dpi=150)
    plt.close(fig)

    print("wrote", HERE / "fig_qtf_highka_convergence.png",
          HERE / "fig_qtf_highka_bem_vs_closed.png")


if __name__ == "__main__":
    main()
