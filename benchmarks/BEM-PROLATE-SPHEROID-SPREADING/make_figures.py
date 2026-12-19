#!/usr/bin/env python3
"""Generate report figures for BEM-PROLATE-SPHEROID-SPREADING.

Figures (saved next to this file):
  fig1_convergence.png   : relative current error vs panel count (log-log),
                           with the 2 % tolerance line.
  fig2_field.png         : BEM normal current density j_n on the 1280-panel
                           spheroid (3-D surface coloured by j_n).
  fig3_profile.png       : BEM j_n(eta) meridian profile vs the Smythe
                           analytical profile (normalised at the equator).

All numbers are read from results.json / recomputed from the BEM solve;
nothing is hand-typed.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402, F401

import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "src"))

from tensorbem.cathodic_protection import solve_cathodic_protection  # noqa: E402
from tensorbem.geometry3d import ellipsoid_mesh  # noqa: E402


def analytic_jn(eta, a, b, sigma, phi0):
    """Smythe prolate-spheroid normal current density j_n(eta).

    eta = polar angle from the long axis.  Integrates exactly to sigma*kappa*phi0.
    """
    e = math.sqrt(1.0 - (b / a) ** 2)
    f = a * e
    xi0 = math.acosh(a / f)
    L = math.atanh(e)
    ch, sh = math.cosh(xi0), math.sinh(xi0)
    return sigma * phi0 / (L * sh * f * np.sqrt(ch ** 2 * np.sin(eta) ** 2
                                                + sh ** 2 * np.cos(eta) ** 2))


def main() -> None:
    with open(os.path.join(_HERE, "results.json")) as fh:
        res = json.load(fh)
    axes = np.asarray(res["semi_axes_m"])
    a, b = float(axes[0]), float(axes[1])
    sigma = float(res["sigma_S_m"])
    phi0 = float(res["potential_V"])
    rel_tol = float(res["tolerance"]["rel_tol"])

    # ------------------------------------------------------------------
    # Figure 1: convergence
    # ------------------------------------------------------------------
    panels = [lv["n_panels"] for lv in res["levels"]]
    errs = [lv["current_rel_error"] for lv in res["levels"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=110)
    ax.loglog(panels, errs, "o-", color="tab:blue", lw=2, ms=7,
              label="BEM total-current rel. error")
    ax.axhline(rel_tol, color="tab:red", ls="--", lw=1.5,
               label=f"tolerance {rel_tol:.0%}")
    ax.set_xlabel("panel count")
    ax.set_ylabel("relative error of total current")
    ax.set_title("Prolate spheroid spreading current: mesh convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    for p, e in zip(panels, errs):
        ax.annotate(f"{e:.2%}", (p, e), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(_HERE, "fig1_convergence.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Re-solve the finest level to get the per-panel field
    # ------------------------------------------------------------------
    finest_sub = max(lv["subdivisions"] for lv in res["levels"])
    mesh = ellipsoid_mesh(finest_sub, axes)
    all_panels = np.arange(mesh.panel_count, dtype=np.int64)
    empty = np.array([], dtype=np.int64)
    result = solve_cathodic_protection(
        mesh, empty, empty, all_panels,
        protection_potential=phi0, anode_potential=phi0, conductivity=sigma,
    )
    jn = result.current_density
    cen = mesh.centroids

    # ------------------------------------------------------------------
    # Figure 2: 2-D unrolled surface map of j_n (eta vs phi)
    # ------------------------------------------------------------------
    r = np.linalg.norm(cen, axis=1)
    eta_p = np.arccos(np.clip(cen[:, 0] / r, -1.0, 1.0))
    phi_p = np.arctan2(cen[:, 2], cen[:, 1])
    neta, nphi = 64, 128
    egrid = np.linspace(0.0, math.pi, neta + 1)
    pgrid = np.linspace(-math.pi, math.pi, nphi + 1)
    E, P = np.meshgrid(egrid, pgrid, indexing="ij")
    J = np.full_like(E, np.nan)
    for i in range(neta):
        for k in range(nphi):
            m = ((eta_p >= egrid[i]) & (eta_p < egrid[i + 1])
                 & (phi_p >= pgrid[k]) & (phi_p < pgrid[k + 1]))
            if np.any(m):
                J[i, k] = jn[m].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    im = ax.pcolormesh(np.degrees(P), np.degrees(E), J,
                       cmap="RdBu_r", shading="auto", vmin=jn.min(), vmax=jn.max())
    ax.set_xlabel(r"azimuth $\phi$ (deg)")
    ax.set_ylabel(r"polar angle $\eta$ from long axis (deg)")
    ax.set_title(f"BEM $j_n$ (A/m$^2$) unrolled surface map, {mesh.panel_count} panels")
    fig.colorbar(im, ax=ax, label="$j_n$ (A/m$^2$)")
    fig.tight_layout()
    fig.savefig(os.path.join(_HERE, "fig2_field.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: meridian profile vs analytical
    # ------------------------------------------------------------------
    r = np.linalg.norm(cen, axis=1)
    eta_bem = np.arccos(np.clip(cen[:, 0] / r, -1.0, 1.0))  # long axis = x
    nb = 60
    edges = np.linspace(0.0, math.pi, nb + 1)
    idx = np.clip(np.digitize(eta_bem, edges) - 1, 0, nb - 1)
    eta_mid = 0.5 * (edges[:-1] + edges[1:])
    jn_bem = np.array([jn[idx == k].mean() if np.any(idx == k) else np.nan
                       for k in range(nb)])
    jn_ana = analytic_jn(eta_mid, a, b, sigma, phi0)
    # normalise both at the equator (eta = pi/2)
    i_eq = int(np.argmin(np.abs(eta_mid - math.pi / 2)))
    jn_bem_n = jn_bem / jn_bem[i_eq]
    jn_ana_n = jn_ana / jn_ana[i_eq]

    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=110)
    deg = np.degrees(eta_mid)
    ax.plot(deg, jn_bem_n, "o-", ms=4, lw=1.5, color="tab:blue",
            label="BEM (1280 panels), normalised at equator")
    ax.plot(deg, jn_ana_n, "-", lw=2, color="tab:red",
            label="Smythe analytical, normalised at equator")
    ax.set_xlabel(r"polar angle $\eta$ from long axis (deg)")
    ax.set_ylabel(r"$j_n / j_n(\eta=90^\circ)$")
    ax.set_title("Meridian current-density profile: BEM vs Smythe")
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_HERE, "fig3_profile.png"))
    plt.close(fig)

    # save the profile arrays for the report table
    prof = {
        "eta_deg": [float(v) for v in deg],
        "jn_bem_norm": [None if np.isnan(v) else float(v) for v in jn_bem_n],
        "jn_ana_norm": [float(v) for v in jn_ana_n],
        "max_profile_rel_dev": float(
            np.nanmax(np.abs(jn_bem_n - jn_ana_n) / np.abs(jn_ana_n))
        ),
    }
    with open(os.path.join(_HERE, "profile.json"), "w") as fh:
        json.dump(prof, fh, indent=2)
    print("figures written; max profile rel dev =",
          f"{prof['max_profile_rel_dev']:.3%}")


if __name__ == "__main__":
    main()
