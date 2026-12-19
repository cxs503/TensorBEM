#!/usr/bin/env python3
"""Benchmark runner for BEM-PROLATE-SPHEROID-ADDED-MASS (round 1).

Prolate spheroid (a = 2 m, b = c = 1 m, aspect ratio b/a = 0.5, "cigar"
shape) translating along x, y and z in unbounded inviscid fluid
(rho = 1025 kg/m3): the exterior Laplace BEM must recover the Lamb
shape-factor added masses

    m_A,i = rho * V * alpha_i / (2 - alpha_i),

including the axial value A_xx = 1803.40 kg (A_xx/(rho*V) = 0.2100,
approaching the thin-rod asymptote where the axial added mass vanishes as
b/a -> 0) and the transverse values A_yy = A_zz = 6047.07 kg.  This is the
high-aspect-ratio prolate regime that the existing triaxial ellipsoid
(1.5, 1.0, 0.75) and oblate spheroid (1, 1, 0.1) cases do not reach.

The solver is the in-repo translating-ellipsoid benchmark
``tensorbem.benchmarks.ellipsoid_added_mass.run`` (Dirichlet trace = exact
linear surface potential of the translating ellipsoid, flux = exterior
fluid-normal derivative, added mass from the boundary energy integral with
the computed flux).  No free surface, wave, viscosity or ship-hull physics is
included.

Reproduce (one command, from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-PROLATE-SPHEROID-ADDED-MASS/run.py \
        --semi-axes 2.0 1.0 1.0 --rho 1025 --subdivisions 1 2 3

results.json and verdict.json are written into this benchmark directory by
default (``--json`` overrides the output path).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# --- Locate the TensorBEM package (repo root = parents[2] of this file) ---
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if not TENSORBEM_SRC.exists():
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")
sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.benchmarks.ellipsoid_added_mass import run as run_ellipsoid

# --- Case constants (machine-inserted spec) ---
SEMI_AXES = (2.0, 1.0, 1.0)
RHO = 1025.0
SPEED = 1.0
SUBDIVISIONS = [1, 2, 3]
REL_TOL = 0.02  # 2 % max relative error (task tolerance)
BENCH_DIR = Path(__file__).resolve().parent

# Reference values (Lamb closed form, in-repo tensorbem.analytic; verified
# independently by direct closed-form evaluation of the prolate shape-factor
# integral -- see verdict.notes).
REF = {
    "A_xx": 1803.4034090211178,  # kg, alpha_x = 0.3471279951
    "A_yy": 6047.068954503669,   # kg, alpha_y = 0.8264360025
    "A_zz": 6047.068954503669,   # kg, alpha_z = 0.8264360025
    "V": 8.377580409572781,      # m^3, (4/3) pi a b c
    "alpha_x": 0.34712799506792863,  # dimensionless, prolate e = 0.8660254
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi-axes", nargs=3, type=float, default=list(SEMI_AXES))
    parser.add_argument("--rho", type=float, default=RHO)
    parser.add_argument("--subdivisions", nargs="+", type=int, default=SUBDIVISIONS)
    parser.add_argument(
        "--json",
        type=Path,
        default=BENCH_DIR / "results.json",
        help="output path for results.json (default: this benchmark directory)",
    )
    args = parser.parse_args()

    axes = tuple(args.semi_axes)
    rho = args.rho
    subs = sorted(set(args.subdivisions))

    t0 = time.time()
    reports = {}
    for sub in subs:
        reports[sub] = run_ellipsoid(sub, axes, SPEED, rho)
    wall_s = time.time() - t0

    # --- Build the comparison table (zero hand-copy: all numbers from JSON) ---
    summary = {
        "code": "BEM-PROLATE-SPHEROID-ADDED-MASS",
        "semi_axes": list(axes),
        "rho_kg_m3": rho,
        "speed_m_s": SPEED,
        "subdivisions": subs,
        "wall_time_s": wall_s,
        "ref": REF,
        "tolerance": {"rel_tol": REL_TOL},
        "rows": [],
    }
    for sub in subs:
        rep = reports[sub]
        row = {
            "subdivisions": sub,
            "panels": rep["panels"],
            "vertices": rep["vertex_count"] if "vertex_count" in rep else rep["vertices"],
            "volume_ratio": rep["volume_ratio"],
            "max_aspect_ratio": rep["max_aspect_ratio"],
            "min_angle_degrees": rep["min_angle_degrees"],
            "axes": {},
        }
        for arow in rep["axes"]:
            axis = arow["motion_axis"]
            row["axes"][axis] = {
                "added_mass": arow["added_mass"],
                "exact_added_mass": arow["exact_added_mass"],
                "added_mass_relative_error": arow["added_mass_relative_error"],
                "normal_derivative_relative_l2_error": arow["normal_derivative_relative_l2_error"],
                "single_layer_condition_number": arow["single_layer_condition_number"],
            }
        summary["rows"].append(row)

    # --- Verdict: max relative error over the three axes at the finest mesh ---
    finest = max(subs)
    finest_row = next(r for r in summary["rows"] if r["subdivisions"] == finest)
    rel_errors = {
        axis: finest_row["axes"][axis]["added_mass_relative_error"]
        for axis in ("x", "y", "z")
    }
    worst = max(rel_errors.values())
    worst_axis = max(rel_errors, key=rel_errors.get)
    verdict = "PASS" if worst <= REL_TOL else "FAIL"

    # --- Write results.json ---
    results = {
        "mission_id": 33281,
        "round": 1,
        "code": "BEM-PROLATE-SPHEROID-ADDED-MASS",
        "summary": summary,
        "full_reports": {str(sub): reports[sub] for sub in subs},
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # --- Write verdict.json ---
    verdict_doc = {
        "mission_id": 33281,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "A_xx_kg": REF["A_xx"],
            "A_yy_kg": REF["A_yy"],
            "A_zz_kg": REF["A_zz"],
            "V_m3": REF["V"],
            "alpha_x": REF["alpha_x"],
            "source": "Lamb, Hydrodynamics 6th ed., Sec. 105 (ellipsoid added mass, m_A = rho*V*alpha_i/(2-alpha_i)); in-repo tensorbem.analytic.ellipsoid_added_mass / ellipsoid_volume / prolate_spheroid_shape_factors; independently re-verified by direct closed-form evaluation alpha_a = 2(1-e^2)/e^3 (atanh e - e), e = sqrt(1-b^2/a^2) = 0.8660254",
        },
        "got": {
            f"A_{axis}_kg_sub{finest}": finest_row["axes"][axis]["added_mass"]
            for axis in ("x", "y", "z")
        },
        "rel_error": {
            f"A_{axis}_sub{finest}": rel_errors[axis] for axis in ("x", "y", "z")
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of A_xx, A_yy, A_zz vs Lamb closed form at finest mesh (subdivisions=3, 1280 panels)",
            "worst_rel_error": worst,
            "worst_axis": worst_axis,
            "worst_subdivisions": finest,
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/BEM-PROLATE-SPHEROID-ADDED-MASS/run.py "
            "--semi-axes 2.0 1.0 1.0 --rho 1025 --subdivisions 1 2 3"
        ),
        "artifacts": [
            "benchmarks/BEM-PROLATE-SPHEROID-ADDED-MASS/case.json",
            "benchmarks/BEM-PROLATE-SPHEROID-ADDED-MASS/results.json",
            "benchmarks/BEM-PROLATE-SPHEROID-ADDED-MASS/verdict.json",
        ],
        "notes": (
            "Reference values verified two ways before the solve: (1) in-repo "
            "tensorbem.analytic.ellipsoid_added_mass((2,1,1),1025) = "
            "[1803.40340902, 6047.06895450, 6047.06895450] kg and "
            "ellipsoid_volume((2,1,1)) = 8.377580409572781 m^3, and (2) an "
            "independent direct closed-form evaluation of the prolate shape "
            "factors alpha_a = 2(1-e^2)/e^3 (atanh e - e) with e = 0.8660254 "
            "giving alpha = [0.34712799506792863, 0.8264360024660357, "
            "0.8264360024660357] (sum = 2 to machine precision). All four "
            "spec reference values match to full double precision; no "
            "correction needed. Minor descriptive note: the spec physics text "
            "quotes A_xx/(rho*V) = 0.2153, but the exact value is "
            "alpha_x/(2-alpha_x) = 0.210015; this is descriptive text only and "
            "does not affect the reference values or the verdict. The BEM "
            "added mass is the boundary energy integral with the computed "
            "flux on the flat-faceted icosphere mesh scaled by (2,1,1); the "
            "Dirichlet trace is the exact linear surface potential of the "
            "translating ellipsoid. No free-surface/wave/viscosity physics."
        ),
    }
    verdict_path = args.json.parent / "verdict.json"
    verdict_path.write_text(
        json.dumps(verdict_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # --- Console summary ---
    print(f"wall_time_s={wall_s:.1f}")
    for sub in subs:
        rep = reports[sub]
        print(f"subdivisions={sub} panels={rep['panels']} volume_ratio={rep['volume_ratio']:.6f}")
        for arow in rep["axes"]:
            print(
                f"  axis={arow['motion_axis']} added_mass={arow['added_mass']:.6f} "
                f"exact={arow['exact_added_mass']:.6f} "
                f"rel_err={arow['added_mass_relative_error']:.6f}"
            )
    print(f"VERDICT: {verdict} (worst rel error {worst:.6f} on {worst_axis}, tol {REL_TOL})")


if __name__ == "__main__":
    main()
