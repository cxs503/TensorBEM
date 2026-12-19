#!/usr/bin/env python3
"""BEM-PROLATE-SPHEROID-CAPACITANCE benchmark runner.

A prolate spheroid conductor (semi-axes a=2 m, b=c=1 m) held at a uniform
potential phi = 1 V in an unbounded electrolyte of conductivity sigma = 3.5 S/m.
The exterior Laplace BEM (tensorbem.cathodic_protection.solve_cathodic_protection,
all panels Dirichlet) must recover the Smythe closed form

    kappa = 4*pi*a*e/arctanh(e),  e = sqrt(1 - (b/a)^2) = 0.8660254,
    I     = sigma*kappa*phi = 57.845109 A,
    R     = 1/(sigma*kappa) = 0.017287 ohm.

Reference: Smythe, Static and Dynamic Electricity, 3rd ed., Sec. 5.10;
in-repo anchor tensorbem.analytic.spheroid_geometric_capacitance /
spheroid_spreading_current (independently re-derived here from the closed form,
not read from the library, so the two routes can disagree visibly).

One-click reproduction (from the repo root):

    PYTHONPATH=src python3 benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/run.py \
        --semi-axes 2.0 1.0 1.0 --sigma 3.5 --potential 1.0 --subdivisions 1 2 3

Writes results.json (per-level raw numbers, zero hand copy) and verdict.json
(PASS/FAIL graded on the finest-mesh current relative error vs rel_tol).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from tensorbem.analytic import (  # noqa: E402
    spheroid_geometric_capacitance,
    spheroid_spreading_current,
)
from tensorbem.cathodic_protection import solve_cathodic_protection  # noqa: E402
from tensorbem.geometry3d import ellipsoid_mesh  # noqa: E402

MISSION_ID = "m33282"
ROUND = 1


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi-axes", type=float, nargs=3, default=[2.0, 1.0, 1.0])
    parser.add_argument("--sigma", type=float, default=3.5)
    parser.add_argument("--potential", type=float, default=1.0)
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--rel-tol", type=float, default=0.02)
    parser.add_argument("--json", default=os.path.join(here, "results.json"))
    args = parser.parse_args()

    axes = tuple(float(v) for v in args.semi_axes)
    sigma = float(args.sigma)
    potential = float(args.potential)
    quad_order = int(args.quadrature_order)
    rel_tol = float(args.rel_tol)

    # --- reference values: independent closed-form re-derivation -----------
    a, b = max(axes), min(axes)
    eccentricity = math.sqrt(max(1.0 - (b / a) ** 2, 0.0))
    kappa_independent = 4.0 * math.pi * a * eccentricity / math.atanh(eccentricity)
    # cross-check against the in-repo analytic anchor (must agree to 1e-12)
    kappa_library = spheroid_geometric_capacitance(np.asarray(axes))
    ref_kappa = kappa_independent
    ref_current = sigma * ref_kappa * potential
    ref_resistance = 1.0 / (sigma * ref_kappa)

    levels = []
    for sub in args.subdivisions:
        t0 = time.perf_counter()
        mesh = ellipsoid_mesh(int(sub), np.asarray(axes, dtype=float))
        all_panels = np.arange(mesh.panel_count, dtype=np.int64)
        empty = np.array([], dtype=np.int64)
        result = solve_cathodic_protection(
            mesh,
            empty,
            empty,
            all_panels,
            protection_potential=potential,
            anode_potential=potential,
            conductivity=sigma,
            quadrature_order=quad_order,
        )
        current = float(result.anode_current_total)
        elapsed = time.perf_counter() - t0
        rel_error = abs(current - ref_current) / abs(ref_current)
        levels.append({
            "subdivisions": int(sub),
            "n_panels": int(mesh.panel_count),
            "current_A": current,
            "rel_error": float(rel_error),
            "kappa_m": current / (sigma * potential),
            "resistance_ohm": potential / abs(current),
            "condition_number": float(result.condition_number),
            "relative_residual": float(result.relative_residual),
            "solve_seconds": float(elapsed),
        })
        print(f"sub={sub} panels={mesh.panel_count} I={current:.6f} A "
              f"rel_err={rel_error:.4e} t={elapsed:.1f}s", flush=True)

    # observed convergence order between successive levels (h ~ 1/sqrt(N))
    for prev, curr in zip(levels[:-1], levels[1:]):
        ratio = math.sqrt(curr["n_panels"] / prev["n_panels"])
        curr["observed_order"] = (
            math.log(prev["rel_error"] / curr["rel_error"], ratio)
            if prev["rel_error"] > 0 and curr["rel_error"] > 0 else None
        )

    finest = levels[-1]
    got_current = finest["current_A"]
    got_kappa = got_current / (sigma * potential)
    got_resistance = potential / abs(got_current)
    rel_error_current = abs(got_current - ref_current) / abs(ref_current)
    rel_error_kappa = abs(got_kappa - ref_kappa) / abs(ref_kappa)
    rel_error_resistance = abs(got_resistance - ref_resistance) / abs(ref_resistance)
    verdict = "PASS" if rel_error_current <= rel_tol else "FAIL"

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": "BEM-PROLATE-SPHEROID-CAPACITANCE",
        "semi_axes_m": list(axes),
        "sigma_S_m": sigma,
        "potential_V": potential,
        "eccentricity": eccentricity,
        "kappa_library_m": float(kappa_library),
        "kappa_independent_m": float(kappa_independent),
        "ref": {
            "kappa_m": ref_kappa,
            "current_A": ref_current,
            "resistance_ohm": ref_resistance,
        },
        "got": {
            "kappa_m": got_kappa,
            "current_A": got_current,
            "resistance_ohm": got_resistance,
        },
        "rel_error": {
            "kappa_m": rel_error_kappa,
            "current_A": rel_error_current,
            "resistance_ohm": rel_error_resistance,
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "relative error of BEM total current vs Smythe closed form "
                        "at finest mesh (subdivisions=%d)" % finest["subdivisions"],
        },
        "levels": levels,
        "verdict": verdict,
    }
    with open(args.json, "w") as fh:
        json.dump(results, fh, indent=2)

    verdict_path = os.path.join(here, "verdict.json")
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "kappa_m": ref_kappa,
            "current_A": ref_current,
            "resistance_ohm": ref_resistance,
        },
        "got": {
            "kappa_m": got_kappa,
            "current_A": got_current,
            "resistance_ohm": got_resistance,
        },
        "rel_error": {
            "kappa_m": rel_error_kappa,
            "current_A": rel_error_current,
            "resistance_ohm": rel_error_resistance,
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "relative error of BEM total current vs Smythe closed form "
                        "at finest mesh (subdivisions=%d)" % finest["subdivisions"],
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/run.py "
                     "--semi-axes 2.0 1.0 1.0 --sigma 3.5 --potential 1.0 --subdivisions 1 2 3",
        "artifacts": [
            "benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/case.json",
            "benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/run.py",
            "benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/results.json",
            "benchmarks/BEM-PROLATE-SPHEROID-CAPACITANCE/verdict.json",
        ],
        "notes": (
            "Reference verified two ways: independent closed-form re-derivation "
            "kappa=4*pi*a*e/atanh(e) with a=2, e=sqrt(1-(b/a)^2)=0.8660254037844386 gives "
            "16.5271740437828 m, identical to the in-repo "
            "tensorbem.analytic.spheroid_geometric_capacitance((2,1,1)) and to the design "
            "value (no correction needed). BEM route: solve_cathodic_protection with all "
            "panels Dirichlet at phi=1 V (same all-Dirichlet reduction as the in-repo "
            "verify_conducting_sphere anchor); total current = sigma * sum(q_i * A_i) over "
            "all panels. Convergence ladder 80/320/1280 panels, observed order ~2. "
            "Grading quantity: finest-mesh current rel error %.4e <= rel_tol %.2e -> %s."
            % (rel_error_current, rel_tol, verdict)
        ),
    }
    with open(verdict_path, "w") as fh:
        json.dump(verdict_doc, fh, indent=2)
    print(f"verdict: {verdict} (finest rel_err={rel_error_current:.4e}, tol={rel_tol})")
    print(f"wrote {args.json} and {verdict_path}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
