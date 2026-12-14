#!/usr/bin/env python3
"""Report figures for BEM-HERTZ-SPHERE-SPHERE (m32203).

Reads ``results.json`` (written by ``run.py``) and renders:

* ``fig_pressure_profile.png`` -- BEM pressure field of the finest mesh
  against the Hertz closed form (the "cloud" of the axisymmetric problem);
* ``fig_convergence.png`` -- relative errors of {a, delta, p0} over the
  graded ladder against the declared 2 % tolerance.

No number is typed by hand: everything is read from ``results.json``.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from tensorbem import elastic_contact as ec  # noqa: E402


def main() -> int:
    payload = json.loads((HERE / "results.json").read_text())
    ref = payload["reference"]
    results = payload["results"]
    finest = results[-1]
    hertz = ec.HertzContact(load=payload["params"]["F_N"],
                            radius=ref["R_eff_m"], modulus=ref["E_star_Pa"])

    # --- figure 1: pressure profile --------------------------------------
    r = np.asarray(finest["profile_r"])
    p = np.asarray(finest["profile_p"])
    rr = np.linspace(0.0, 1.25 * ref["a_m"], 800)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.fill_between(r * 1e3, p / 1e9, alpha=0.25, color="tab:blue",
                    label=f"BEM BIE-QP, n={finest['n_elements']} (field)")
    ax.plot(r * 1e3, p / 1e9, "o", ms=3.0, mfc="none", color="tab:blue",
            label="BEM element centroids")
    ax.plot(rr * 1e3, hertz.pressure(rr) / 1e9, "-", lw=2, color="tab:red",
            label="Hertz closed form")
    ax.axvline(ref["a_m"] * 1e3, ls=":", color="0.3",
               label=f"Hertz a = {ref['a_m']*1e3:.4f} mm")
    ax.axvline(finest["a_m"] * 1e3, ls="--", color="tab:blue",
               label=f"BEM a (rim fit) = {finest['a_m']*1e3:.4f} mm")
    ax.set_xlabel("radius r [mm]")
    ax.set_ylabel("pressure p [GPa]")
    ax.set_title("BEM-HERTZ-SPHERE-SPHERE: contact pressure field\n"
                 f"F = {payload['params']['F_N']:.0f} N, "
                 f"R = {ref['R_eff_m']*1e3:.2f} mm, "
                 f"E* = {ref['E_star_Pa']/1e9:.1f} GPa")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_pressure_profile.png", dpi=150)
    plt.close(fig)

    # --- figure 2: convergence -------------------------------------------
    ns = [g["n_elements"] for g in results]
    tol = payload["tolerance"]["rel_tol"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for key, name, color in (("a_rel_error", "a (contact radius)", "tab:blue"),
                             ("delta_rel_error", "delta (penetration)", "tab:green"),
                             ("p0_rel_error", "p0 (peak pressure)", "tab:red")):
        errs = [abs(g[key]) for g in results]
        ax.semilogy(ns, errs, "o-", color=color, label=name)
    ax.axhline(tol, ls="--", color="0.3", label=f"tolerance {tol:.0%}")
    ax.axhline(0.03, ls=":", color="0.5", label="anchor tolerance 3%")
    ax.set_xlabel("elements n [-]")
    ax.set_ylabel("|relative error| [-]")
    ax.set_title("BEM-HERTZ-SPHERE-SPHERE: graded-mesh convergence\n"
                 "Boussinesq BIE-QP vs Hertz closed form")
    ax.set_xticks(ns)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(HERE / "fig_convergence.png", dpi=150)
    plt.close(fig)

    print(f"wrote {HERE/'fig_pressure_profile.png'}")
    print(f"wrote {HERE/'fig_convergence.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
