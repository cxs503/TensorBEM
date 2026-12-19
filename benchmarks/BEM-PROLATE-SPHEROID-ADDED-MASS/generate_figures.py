#!/usr/bin/env python3
"""Generate report figures for BEM-PROLATE-SPHEROID-ADDED-MASS.

Reads results.json (written by run.py) and produces two PNGs:
  1. convergence.png  -- relative error of A_xx/A_yy/A_zz vs panel count
                          (log-x), with the 2 % tolerance line.
  2. comparison.png   -- BEM vs Lamb closed form at the finest mesh
                          (grouped bars, log-y).

All numbers are read from results.json (zero hand-copy).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
RESULTS = BENCH_DIR / "results.json"
REL_TOL = 0.02


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    summary = data["summary"]
    rows = summary["rows"]
    ref = summary["ref"]

    # --- Figure 1: convergence ---
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    colors = {"x": "#1f77b4", "y": "#d62728", "z": "#2ca02c"}
    for axis in ("x", "y", "z"):
        panels = [r["panels"] for r in rows]
        errs = [r["axes"][axis]["added_mass_relative_error"] for r in rows]
        ax.loglog(panels, errs, "o-", color=colors[axis],
                  label=f"A_{axis} rel. error")
    ax.axhline(REL_TOL, color="k", ls="--", lw=1.2,
               label=f"tolerance {REL_TOL:.0%}")
    ax.set_xlabel("panels (flat-faceted icosphere scaled by (2,1,1))")
    ax.set_ylabel("relative error vs Lamb closed form")
    ax.set_title("Prolate spheroid (2,1,1) added-mass convergence\n"
                 "BEM exterior Laplace vs Lamb shape factors")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "convergence.png")
    plt.close(fig)

    # --- Figure 2: BEM vs Lamb at finest mesh ---
    finest = max(rows, key=lambda r: r["panels"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    labels = ["A_xx (axial)", "A_yy (transv.)", "A_zz (transv.)"]
    ref_vals = [ref["A_xx"], ref["A_yy"], ref["A_zz"]]
    got_vals = [finest["axes"][a]["added_mass"] for a in ("x", "y", "z")]
    x = range(3)
    w = 0.38
    ax.bar([i - w / 2 for i in x], ref_vals, width=w, color="#7f7f7f",
           label="Lamb closed form (ref)")
    ax.bar([i + w / 2 for i in x], got_vals, width=w, color="#1f77b4",
           label=f"BEM, {finest['panels']} panels (got)")
    for i, (rv, gv) in enumerate(zip(ref_vals, got_vals)):
        err = abs(gv - rv) / rv
        ax.text(i + w / 2, gv * 1.02, f"{err:.2%}", ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("added mass (kg, log scale)")
    ax.set_title(f"Prolate spheroid (a=2, b=c=1 m), rho=1025 kg/m3\n"
                 f"added mass vs Lamb closed form at {finest['panels']} panels")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(BENCH_DIR / "comparison.png")
    plt.close(fig)

    print(f"wrote {BENCH_DIR / 'convergence.png'}")
    print(f"wrote {BENCH_DIR / 'comparison.png'}")


if __name__ == "__main__":
    main()
