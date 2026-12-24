#!/usr/bin/env python3
"""Render the two comparison figures for BEM-SUBMERGED-SPHERE-DIFF from the
rerun results.json (independent re-review m35028):

  fig1: |Fx|, |Fz| vs ka - BEM (markers) vs Thorne/Wang/Linton multipole (line)
  fig2: relative error vs ka with the 2 % tolerance band

All numbers are read from results.json (zero hand-copy).

Run:  python benchmarks/BEM-SUBMERGED-SPHERE-DIFF/make_comparison_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent


def main() -> None:
    r = json.loads((HERE / "results.json").read_text())
    rows = r["results"]
    ka = [row["ka"] for row in rows]
    fx_bem = [row["abs_fx_bem"] for row in rows]
    fz_bem = [row["abs_fz_bem"] for row in rows]
    fx_ref = [row["abs_fx_ref"] for row in rows]
    fz_ref = [row["abs_fz_ref"] for row in rows]
    e_fx = [row["fx_rel_error"] for row in rows]
    e_fz = [row["fz_rel_error"] for row in rows]
    tol = r["case"]["rel_tol"]

    # ---- fig 1: forces vs ka ----
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(ka, fx_ref, "b-o", lw=1.6, label="multipole ref |Fx| (surge)")
    ax.plot(ka, fx_bem, "b--s", lw=1.2, ms=7, label="BEM |Fx| (surge)")
    ax.plot(ka, fz_ref, "r-o", lw=1.6, label="multipole ref |Fz| (heave)")
    ax.plot(ka, fz_bem, "r--s", lw=1.2, ms=7, label="BEM |Fz| (heave)")
    ax.set_yscale("log")
    ax.set_xlabel("ka (-)")
    ax.set_ylabel("|exciting force| (N per unit amplitude)")
    ax.set_title("Submerged sphere (a=1 m, f/a=2): exciting forces vs ka\n"
                 "3-D free-surface BEM (320 panels) vs Thorne/Wang/Linton multipole")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_forces_vs_ka_audit.png", dpi=130)
    plt.close(fig)

    # ---- fig 2: relative error vs ka ----
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(ka, [100 * e for e in e_fx], "b-o", lw=1.6, label="rel err |Fx| (surge)")
    ax.plot(ka, [100 * e for e in e_fz], "r-o", lw=1.6, label="rel err |Fz| (heave)")
    ax.axhline(100 * tol, color="k", ls=":", lw=1.4, label=f"tolerance {100*tol:.0f} %")
    ax.axhline(3.0, color="gray", ls="--", lw=1.0, label="3 % (report gate)")
    ax.set_xlabel("ka (-)")
    ax.set_ylabel("relative error (%)")
    ax.set_title(f"Worst rel error {100*r['worst_rel_error']:.2f} % ({r['worst_key']}) "
                 f"< {100*tol:.0f} % tol  ->  {r['verdict']}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_error_vs_ka_audit.png", dpi=130)
    plt.close(fig)

    print(f"[written] {HERE/'fig_forces_vs_ka_audit.png'}")
    print(f"[written] {HERE/'fig_error_vs_ka_audit.png'}")


if __name__ == "__main__":
    main()
