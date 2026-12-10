#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-RAD.

Runs the floating hemisphere radiation problem at low ka (0.05, 0.1, 0.2)
and checks the added mass against the Hulme (1982) reference.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[3]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation

# --- Constants ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2 * math.pi * RADIUS**3 / 3  # Exact displaced volume
KA_VALUES = [0.05, 0.1, 0.2]
SUBDIVISIONS = 4  # 4 * 4**4 = 1024 panels
REF_TERMS = 48
REF_QUAD_ORDER = 128
REL_TOL = 0.05    # 5% tolerance


def run_case(out_dir: Path, ka_values: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate mesh once (frequency independent)
    mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
    n_panels = len(mesh.faces)
    print(f"Mesh: {n_panels} panels, subdivisions={SUBDIVISIONS}")

    results = []
    all_pass = True

    for ka in ka_values:
        # `nu` is the wavenumber k: the solver forms omega = sqrt(g*nu) and the
        # deep-water dispersion omega^2 = g k gives nu = k = ka/a.  Passing
        # ka**2 (mission 31029) silently solved the problem at k = ka^2, i.e.
        # at the wrong frequency; see mission 31302.
        nu = ka / RADIUS
        print(f"Running ka={ka:.2f} (nu={nu:.4f})...")

        # Solve radiation for surge (mode 0) and heave (mode 2); the interior
        # CHIEF null-field equations are the ones the verified band harness
        # (tensorbem.benchmarks.hulme_hemisphere_case) uses.
        ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
        result = solve_radiation_3d(
            mesh=mesh,
            nu=nu,
            modes=[0, 2],  # surge and heave
            density=DENSITY,
            gravity=GRAVITY,
            operators=ops,
        )

        # Extract added mass
        A11 = result.added_mass[0, 0]
        A33 = result.added_mass[1, 1]

        # Normalize
        A11_norm = A11 / (DENSITY * EXACT_NABLA)
        A33_norm = A33 / (DENSITY * EXACT_NABLA)

        # Get reference
        ref = hulme_hemisphere_radiation(
            ka, radius=RADIUS, amplitude=1.0,
            density=DENSITY, gravity=GRAVITY,
            n_terms=REF_TERMS, quad_order=REF_QUAD_ORDER
        )
        ref_A11 = ref.surge_added_mass_dimless
        ref_A33 = ref.heave_added_mass_dimless

        # Calculate errors
        err_A11 = abs(A11_norm - ref_A11) / abs(ref_A11) if ref_A11 != 0 else 0.0
        err_A33 = abs(A33_norm - ref_A33) / abs(ref_A33) if ref_A33 != 0 else 0.0

        print(f"  A11: {A11_norm:.6f} (ref: {ref_A11:.6f}, err: {err_A11:.4%})")
        print(f"  A33: {A33_norm:.6f} (ref: {ref_A33:.6f}, err: {err_A33:.4%})")

        if err_A33 > REL_TOL:
            all_pass = False
            print(f"  FAIL: A33 error {err_A33:.4%} > {REL_TOL:.4%}")

        results.append({
            "ka": float(ka),
            "A11_dimless": float(A11_norm),
            "A33_dimless": float(A33_norm),
            "ref_A11": float(ref_A11),
            "ref_A33": float(ref_A33),
            "err_A11": float(err_A11),
            "err_A33": float(err_A33),
            "pass_A33": bool(err_A33 <= REL_TOL)
        })

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict - tolerance is for ka=0.05 specifically
    ka05_result = results[0]
    ka05_pass = ka05_result["err_A33"] <= REL_TOL

    verdict = {
        "mission_id": 31029,
        "reverified_by_mission": 31302,
        "round": 1,
        "verdict": "PASS" if ka05_pass else "FAIL",
        "ref": {
            # ka -> 0 rigid-lid endpoint of the *floating* hemisphere: the
            # even-mode double-body series (benchmarks/verified/
            # bem_rigid_lid_hemisphere, 0.830954).  The 8/9 = 0.8889 figure
            # used by missions 30601/31029 is not that endpoint (mission 31302).
            "A33_ka0_limit": 0.8309541475908423,
            "A33_ka05_hulme": float(ka05_result["ref_A33"]),
            "source": "Hulme (1982) J. Fluid Mech. 121:443-463"
        },
        "got": {
            "A33_ka05": float(ka05_result["A33_dimless"]),
            "A33_ref_ka05": float(ka05_result["ref_A33"])
        },
        "rel_error": {
            "A33_ka05": float(ka05_result["err_A33"])
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "A33/(rho*nabla) at ka=0.05 vs Hulme (1982) reference"
        },
        "repro_cmd": f"PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD/run.py --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD --ka 0.05 0.1 0.2",
        "artifacts": [str(results_path)],
        "notes": f"Mesh: {n_panels} panels. A33 at ka=0.05 error {ka05_result['err_A33']:.4%} {'<=' if ka05_pass else '>'} {REL_TOL:.4%} tolerance -> {'PASS' if ka05_pass else 'FAIL'}. Driver fixed by mission 31302: the nu argument of solve_radiation_3d is the wavenumber k = ka/a (mission 31029 passed ka**2 and solved the wrong frequency); the interior CHIEF equations are now enabled."
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if ka05_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD")
    parser.add_argument("--ka", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out), args.ka))
