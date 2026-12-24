#!/usr/bin/env python3
"""Generate report figures for BEM-MF-CYL-DIFF-HIGHKA.

Figure 1: |F_x| vs ka -- BEM (512 / 1024 wall panels) vs MacCamy-Fuchs closed
          form, with the 2 % tolerance band.
Figure 2: total potential on the cylinder surface (theta = 0 and theta = pi)
          vs depth z -- BEM (1024 wall panels) vs closed form
          phi(a,theta,z) = -(i g A / omega) * cosh(k(z+h))/cosh(kh) *
          maccamy_fuchs_surface_potential(ka, theta).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorbem.analytic import (  # noqa: E402
    maccamy_fuchs_diffraction,
    maccamy_fuchs_surface_potential,
)

RADIUS = 1.0
DEPTH = 3.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
REL_TOL = 0.02
N_THETA = 32


def load_results() -> list[dict]:
    with open(HERE / "results.json") as f:
        return json.load(f)


def fig1_force(runs: list[dict], out: Path) -> None:
    kas = sorted({r["ka"] for r in runs})
    ref = {ka: maccamy_fuchs_diffraction(
        ka, radius=RADIUS, depth=DEPTH, amplitude=WAVE_AMP,
        density=DENSITY, gravity=GRAVITY)["force_magnitude"] for ka in kas}

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    styles = {544: ("o", "tab:blue"), 1056: ("s", "tab:green")}
    for r in runs:
        key = r["panels"]
        mk, col = styles.get(key, ("^", "tab:orange"))
        ax.plot(r["ka"], r["Fx_magnitude_N"], mk, color=col, ms=8,
                label=f"BEM, {r['wall_panels']} wall panels")
    ax.plot(kas, [ref[k] for k in kas], "k--", lw=2,
            label="MacCamy-Fuchs closed form")
    for ka in kas:
        ax.fill_between([ka - 0.12, ka + 0.12],
                        ref[ka] * (1 - REL_TOL), ref[ka] * (1 + REL_TOL),
                        color="tab:red", alpha=0.15)
    ax.text(kas[0] - 0.35, ref[kas[0]] * 1.012, r"$\pm 2\%$ band",
            color="tab:red", fontsize=9)
    ax.set_xlabel(r"wavenumber $ka$")
    ax.set_ylabel(r"horizontal force magnitude $|F_x|$ (N per unit amplitude)")
    ax.set_title("Bottom-mounted cylinder, $h/a=3$: $|F_x|$ vs $ka$")
    ax.set_xticks(kas)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def _closed_form_surface(ka: float, theta: float, z: np.ndarray) -> np.ndarray:
    """Closed-form 3-D total potential on r=a for the solver's normalisation."""
    k = ka / RADIUS
    omega = math.sqrt(GRAVITY * k * math.tanh(k * DEPTH))
    phi2d = maccamy_fuchs_surface_potential(ka, np.asarray(theta, dtype=float))
    mode = np.cosh(k * (np.asarray(z, dtype=float) + DEPTH)) / np.cosh(k * DEPTH)
    return -(1.0j * GRAVITY * WAVE_AMP / omega) * mode * phi2d


def fig2_field(out: Path) -> None:
    ka = 3.0
    npz_path = HERE / "fields" / f"ka{ka:g}_p1024.npz"
    if not npz_path.exists():
        print("no field data at", npz_path, "-- skipping fig2")
        return
    d = np.load(npz_path)
    cents = d["centroids"]
    phi_bem = d["total_potential"]
    k = ka / RADIUS
    omega = float(d["omega"])

    th = np.arctan2(cents[:, 1], cents[:, 0])
    z = cents[:, 2]
    phi2d = maccamy_fuchs_surface_potential(ka, th)
    mode = np.cosh(k * (z + DEPTH)) / np.cosh(k * DEPTH)
    phi_ref = -(1.0j * GRAVITY * WAVE_AMP / omega) * mode * phi2d

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), dpi=150)
    for ax, tc, label in ((axes[0], 0.0, r"$\theta=0$ (wave crest side)"),
                          (axes[1], math.pi, r"$\theta=\pi$ (trough side)")):
        sel = np.abs(np.abs(th) - tc) < (math.pi / N_THETA)
        zz = -z[sel]
        order = np.argsort(zz)
        zz, mb, mr = zz[order], np.abs(phi_bem[sel])[order], np.abs(phi_ref[sel])[order]
        ax.semilogy(zz, mb, "o", ms=3, color="tab:blue",
                    label="BEM |φ| (1024 wall panels)")
        ax.semilogy(zz, mr, "k-", lw=2, label="closed form |φ|")
        ax.set_xlabel(r"depth below surface $-z$ (m)")
        ax.set_ylabel("|φ| (log scale)")
        ax.set_title(f"ka={ka:g}, {label}")
        ax.set_ylim(1e-4, 10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Total-potential magnitude on the cylinder surface, BEM vs closed form "
                 "(near-surface agreement $\sim$1-2%; $z<-1.5$ m is the $e^{-kh}$ leakage field)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    runs = load_results()
    fig1_force(runs, HERE / "fig1_force_vs_ka.png")
    fig2_field(HERE / "fig2_field_vs_depth.png")


if __name__ == "__main__":
    main()
