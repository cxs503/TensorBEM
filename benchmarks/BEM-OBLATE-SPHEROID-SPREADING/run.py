#!/usr/bin/env python3
"""Run BEM-OBLATE-SPHEROID-SPREADING benchmark case (one-click reproduce).

Exterior 3-D Laplace Dirichlet BEM on an oblate spheroid (a=b=1 m, c=0.3 m)
held at a uniform potential phi=-1 V in an unbounded medium of conductivity
sigma=3.5 S/m.  The total spreading current must recover the Smythe closed
form

    I = sigma * kappa * phi,   kappa = 4*pi*b*e/arctan(e*b/a)  (oblate),

which is the DNV-RP-B401 spreading resistance R = 1/(sigma*|kappa|) for a
non-spherical geometry (the BEM-CATHODIC-SPHERE anchor only reaches the
spherical limit kappa = 4*pi*a).

Two independent current routes are reported per mesh level:

* surface route  -- sum of the panel current density j_n = sigma*q over the
  closed surface (the discrete Ohm-law flux);
* far-field route -- monopole recovery I_R = 4*pi*sigma*R*<phi> on enclosing
  spheres with a 1/R extrapolation (Gauss-law cross-check, in-repo
  ``far_field_current``).

All reference numbers are computed here from the in-repo closed forms
(``tensorbem.analytic.spheroid_geometric_capacitance`` /
``spheroid_spreading_current``); nothing is hand-typed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from tensorbem.analytic import (
    spheroid_geometric_capacitance,
    spheroid_spreading_current,
)
from tensorbem.cathodic_protection import (
    far_field_current,
    solve_cathodic_protection,
)
from tensorbem.geometry3d import ellipsoid_mesh


def run_level(
    subdivisions: int,
    semi_axes: tuple[float, float, float],
    potential: float,
    sigma: float,
    quadrature_order: int,
) -> dict:
    """Solve one mesh level and return the two current routes + diagnostics."""
    mesh = ellipsoid_mesh(subdivisions, semi_axes)
    n = mesh.panel_count
    all_panels = np.arange(n)

    t0 = time.perf_counter()
    result = solve_cathodic_protection(
        mesh,
        coated_panels=np.zeros(0, dtype=np.int64),
        damaged_panels=all_panels,
        anode_panels=np.zeros(0, dtype=np.int64),
        protection_potential=potential,
        anode_potential=potential,
        conductivity=sigma,
        quadrature_order=quadrature_order,
    )
    solve_s = time.perf_counter() - t0

    # Surface route: total current = sum j_n dS = sigma * sum q dS.
    current_surface = float(np.sum(result.current_density * result.panel_areas))

    # Far-field route: monopole recovery on enclosing spheres (Gauss law).
    ff = far_field_current(mesh, result, conductivity=sigma)
    current_farfield = float(ff["extrapolated_current_A"])

    # Derived geometric capacitance and spreading resistance from the BEM
    # current: kappa = I/(sigma*phi), R = |phi|/|I|.
    kappa_bem = current_surface / (sigma * potential)
    resistance_bem = abs(potential) / abs(current_surface)

    return {
        "subdivisions": int(subdivisions),
        "panels": int(n),
        "solve_seconds": solve_s,
        "current_A_surface": current_surface,
        "current_A_farfield": current_farfield,
        "route_agreement_rel": abs(current_farfield - current_surface)
        / abs(current_surface),
        "kappa_m": kappa_bem,
        "resistance_ohm": resistance_bem,
        "condition_number": float(result.condition_number),
        "relative_residual": float(result.relative_residual),
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    case = json.loads((here / "case.json").read_text())

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi-axes", type=float, nargs=3,
                        default=case["params"]["semi_axes_m"])
    parser.add_argument("--sigma", type=float,
                        default=float(case["params"]["sigma_S_m"]))
    parser.add_argument("--potential", type=float,
                        default=float(case["params"]["potential_V"]))
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--quadrature-order", type=int,
                        default=int(case["params"].get("quadrature_order", 8)))
    parser.add_argument("--json", type=str, default=str(here / "results.json"))
    args = parser.parse_args()

    semi_axes = tuple(args.semi_axes)
    rel_tol = float(case["tolerance"]["rel_tol"])

    # Closed-form references (in-repo, no hand-typed numbers).
    kappa_ref = spheroid_geometric_capacitance(semi_axes)
    current_ref = spheroid_spreading_current(semi_axes, args.potential, args.sigma)
    resistance_ref = 1.0 / (args.sigma * abs(kappa_ref))

    levels = []
    for sub in args.subdivisions:
        print(f"[level subdivisions={sub}] solving ...", flush=True)
        levels.append(run_level(sub, semi_axes, args.potential, args.sigma,
                                args.quadrature_order))
        lv = levels[-1]
        print(f"  panels={lv['panels']}  I_surface={lv['current_A_surface']:.6f} A  "
              f"I_farfield={lv['current_A_farfield']:.6f} A  "
              f"route_agree={lv['route_agreement_rel']:.2e}  "
              f"({lv['solve_seconds']:.1f} s)", flush=True)

    # Convergence order between the two finest levels (panel count x4).
    if len(levels) >= 2:
        e_fine = abs(levels[-1]["current_A_surface"] - current_ref)
        e_coarse = abs(levels[-2]["current_A_surface"] - current_ref)
        ratio = levels[-1]["panels"] / levels[-2]["panels"]
        order = math.log(e_coarse / e_fine) / math.log(ratio) if e_fine > 0 else float("nan")
    else:
        order = float("nan")

    # Per-level relative errors vs the closed form (surface route).
    for lv in levels:
        lv["rel_error_current"] = abs(lv["current_A_surface"] - current_ref) / abs(current_ref)
        lv["rel_error_kappa"] = abs(lv["kappa_m"] - kappa_ref) / abs(kappa_ref)
        lv["rel_error_resistance"] = abs(lv["resistance_ohm"] - resistance_ref) / abs(resistance_ref)

    finest = levels[-1]
    verdict = "PASS" if finest["rel_error_current"] <= rel_tol else "FAIL"

    out = {
        "code": case["code"],
        "params": {
            "semi_axes_m": list(semi_axes),
            "sigma_S_m": args.sigma,
            "potential_V": args.potential,
            "quadrature_order": args.quadrature_order,
            "subdivisions": [lv["subdivisions"] for lv in levels],
        },
        "ref": {
            "kappa_m": kappa_ref,
            "current_A": current_ref,
            "resistance_ohm": resistance_ref,
        },
        "levels": levels,
        "convergence_order_finest_pair": order,
        "tolerance": case["tolerance"],
        "verdict": verdict,
    }
    Path(args.json).write_text(json.dumps(out, indent=2))
    print(f"\nref: kappa={kappa_ref:.6f} m  I={current_ref:.6f} A  R={resistance_ref:.6f} ohm")
    print(f"finest (subdivisions={finest['subdivisions']}): "
          f"I_surface={finest['current_A_surface']:.6f} A  "
          f"rel_err={finest['rel_error_current']:.4%}  "
          f"(tol {rel_tol:.0%})  -> {verdict}")
    print(f"results written to {args.json}")


if __name__ == "__main__":
    main()
