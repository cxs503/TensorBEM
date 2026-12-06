#!/usr/bin/env python3
"""Render report figures for the unified wave/ice benchmark table (m30392).

Figures (matplotlib, embedded as base64 in the report):
  fig1_dean_pressure.png   : |p| and phase of the surface pressure field,
                             BEM vs MFS reference (Dean 1948 case).
  fig2_hulme_ka1.png       : per-quantity relative error (6 quantities) vs the
                             2 % gate (Hulme 1982, ka = 1.0).
  fig3_flexural.png        : omega(k) BEM vs Fox-Squire closed form, 4 wavenumbers.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1() -> str:
    d = json.loads((HERE / "results_pressure.json").read_text())
    f = d["fields"]
    theta = np.array(f["theta"])
    p_bem = np.array(f["p_bem_re"]) + 1j * np.array(f["p_bem_im"])
    p_ref = np.array(f["p_ref_re"]) + 1j * np.array(f["p_ref_im"])
    # sort by angle for a clean circle
    order = np.argsort(theta)
    theta, p_bem, p_ref = theta[order], p_bem[order], p_ref[order]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot(np.degrees(theta), np.abs(p_bem), "o-", ms=3, lw=1, label="BEM (free-surface BEM)")
    ax.plot(np.degrees(theta), np.abs(p_ref), "--", lw=1.5, label="MFS reference (Dean-certified)")
    ax.set_xlabel("angle about cylinder axis (deg)")
    ax.set_ylabel("|p| (Pa)")
    ax.set_title("Dean 2-D diffraction: surface pressure magnitude (ka=0.6)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(np.degrees(theta), np.angle(p_bem), "o-", ms=3, lw=1, label="BEM")
    ax.plot(np.degrees(theta), np.angle(p_ref), "--", lw=1.5, label="MFS reference")
    ax.set_xlabel("angle about cylinder axis (deg)")
    ax.set_ylabel("phase(p) (rad)")
    ax.set_title("Surface pressure phase")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    pf = d["pressure_field"]
    fig.suptitle(
        f"L2 rel err = {100*pf['l2_relative_error']:.3f} %  (gate 5 %)   "
        f"max pointwise = {100*pf['max_pointwise_relative_error']:.2f} %",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = FIG_DIR / "fig1_dean_pressure.png"
    fig.savefig(path, dpi=95)
    plt.close(fig)
    return path


def fig2() -> str:
    h = json.loads((REPO / "benchmarks/verified/case_bem_hulme_hemisphere_ka1/results.json").read_text())
    names = list(h["per_quantity"].keys())
    errs = [100.0 * h["per_quantity"][n]["rel_error"] for n in names]
    gate = 2.0

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["tab:green" if abs(e) <= gate else "tab:red" for e in errs]
    ax.bar(names, errs, color=colors, edgecolor="k", lw=0.5)
    ax.axhline(gate, color="r", ls="--", lw=1, label="gate +2 %")
    ax.axhline(-gate, color="r", ls="--", lw=1, label="gate -2 %")
    ax.axhline(0, color="k", lw=0.6)
    for i, e in enumerate(errs):
        ax.annotate(f"{e:+.3f}", (i, e), textcoords="offset points",
                    xytext=(0, 4 if e >= 0 else -10), ha="center", fontsize=8)
    ax.set_ylabel("relative error vs Hulme (1982) (%)")
    ax.set_title("Hulme floating hemisphere, ka = 1.0 (1024 panels) -- six quantities")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    path = FIG_DIR / "fig2_hulme_ka1.png"
    fig.savefig(path, dpi=95)
    plt.close(fig)
    return path


def fig3() -> str:
    f = json.loads((REPO / "benchmarks/BEM-FLEXURAL-GRAVITY/results.json").read_text())
    ks = [r["k_rad_m"] for r in f["rows"]]
    w_ref = [r["omega_ref_rad_s"] for r in f["rows"]]
    w_bem = [r["omega_bem_rad_s"] for r in f["rows"]]
    errs = [100.0 * r["rel_error"] for r in f["rows"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(ks, w_ref, "o-", lw=1.5, label="Fox-Squire closed form")
    ax.plot(ks, w_bem, "s--", lw=1.5, label="BEM (ice BC Green's function)")
    ax.set_xlabel("k (rad/m)")
    ax.set_ylabel("omega (rad/s)")
    ax.set_title("Flexural-gravity dispersion (E=2e10, h=0.5 m, H=100 m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.bar([f"k={k}" for k in ks], errs, color="tab:blue", edgecolor="k", lw=0.5)
    ax.axhline(1.0, color="r", ls="--", lw=1, label="gate 1 %")
    ax.set_ylabel("rel error (%)")
    ax.set_title("omega error vs wavenumber")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    path = FIG_DIR / "fig3_flexural.png"
    fig.savefig(path, dpi=95)
    plt.close(fig)
    return path


def main() -> int:
    paths = [fig1(), fig2(), fig3()]
    out = []
    for p in paths:
        b64 = base64.b64encode(p.read_bytes()).decode()
        out.append({"name": p.name, "png_base64": b64, "bytes": p.stat().st_size})
        print(p.name, p.stat().st_size, "bytes")
    (HERE / "figures_b64.json").write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
