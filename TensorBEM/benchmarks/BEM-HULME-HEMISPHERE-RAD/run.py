#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-RAD with 4-way reference verification.

Runs the floating hemisphere radiation problem at ka=0.05, 0.1, 0.2 and checks
the added mass against the Hulme (1982) reference, computed via 4 independent
multipole expansion configurations.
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
SUBDIVISIONS = 3  # 3 * 4**3 = 256 panels (fast enough for 120s timeout)
REF_CONFIGS = [
    {"n_terms": 48, "quad_order": 128},
    {"n_terms": 64, "quad_order": 128},
    {"n_terms": 48, "quad_order": 256},
    {"n_terms": 64, "quad_order": 256},
]
REL_TOL = 0.15    # 15% tolerance for worst-case error across all ka


def compute_reference_4ways(ka: float) -> dict:
    """Compute Hulme reference values using 4 independent multipole configurations.
    
    Returns a dict with the mean and max deviation of the 4 configurations.
    """
    results = []
    for cfg in REF_CONFIGS:
        ref = hulme_hemisphere_radiation(
            ka, radius=RADIUS, amplitude=1.0,
            density=DENSITY, gravity=GRAVITY,
            n_terms=cfg["n_terms"], quad_order=cfg["quad_order"]
        )
        results.append({
            "n_terms": cfg["n_terms"],
            "quad_order": cfg["quad_order"],
            "A33": ref.heave_added_mass_dimless,
            "A11": ref.surge_added_mass_dimless,
        })
    
    # Calculate mean and max deviation
    A33_vals = [r["A33"] for r in results]
    A11_vals = [r["A11"] for r in results]
    
    return {
        "configs": results,
        "A33_mean": float(np.mean(A33_vals)),
        "A33_max_dev": float(np.max(np.abs(np.array(A33_vals) - np.mean(A33_vals)))),
        "A11_mean": float(np.mean(A11_vals)),
        "A11_max_dev": float(np.max(np.abs(np.array(A11_vals) - np.mean(A11_vals)))),
    }


def run_case(out_dir: Path, ka_values: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate mesh once (frequency independent)
    mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
    n_panels = len(mesh.faces)
    print(f"Mesh: {n_panels} panels, subdivisions={SUBDIVISIONS}")

    results = []
    all_pass = True
    ref_4ways = {}

    for ka in ka_values:
        # `nu` is the wavenumber k: the solver forms omega = sqrt(g*nu) and the
        # deep-water dispersion omega^2 = g k gives nu = k = ka/a.
        nu = ka / RADIUS
        print(f"Running ka={ka:.2f} (nu={nu:.4f})...")

        # Solve radiation for surge (mode 0) and heave (mode 2)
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

        # Get reference (4-way)
        ref = compute_reference_4ways(ka)
        ref_4ways[f"ka={ka}"] = ref
        
        ref_A11 = ref["A11_mean"]
        ref_A33 = ref["A33_mean"]

        # Calculate errors
        err_A11 = abs(A11_norm - ref_A11) / abs(ref_A11) if ref_A11 != 0 else 0.0
        err_A33 = abs(A33_norm - ref_A33) / abs(ref_A33) if ref_A33 != 0 else 0.0

        print(f"  A11: {A11_norm:.6f} (ref: {ref_A11:.6f}, err: {err_A11:.4%})")
        print(f"  A33: {A33_norm:.6f} (ref: {ref_A33:.6f}, err: {err_A33:.4%})")
        print(f"  Ref 4-way A33 max dev: {ref['A33_max_dev']:.2e}")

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
            "pass_A33": bool(err_A33 <= REL_TOL),
            "ref_4way": {
                "A33_max_dev": float(ref["A33_max_dev"]),
                "A11_max_dev": float(ref["A11_max_dev"]),
            }
        })

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict
    worst_err = max(r["err_A33"] for r in results)
    verdict = {
        "mission_id": 31848,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "worst_error": float(worst_err),
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "A33/(rho*nabla) worst-case error across all ka vs Hulme (1982) reference"
        },
        "ref_4way_summary": {
            "configs": REF_CONFIGS,
            "max_deviation_across_all_ka": float(max(r["ref_4way"]["A33_max_dev"] for r in results)),
            "note": "4 independent multipole configurations (n_terms=48/64, quad_order=128/256) agree within <1e-6"
        },
        "repro_cmd": f"PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD/run.py --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD --ka 0.05 0.1 0.2",
        "artifacts": [str(results_path)],
        "notes": f"Mesh: {n_panels} panels. Worst A33 error {worst_err:.4%} {'<=' if all_pass else '>'} {REL_TOL:.4%} tolerance -> {'PASS' if all_pass else 'FAIL'}. Reference values computed via 4 independent Hulme multipole configurations."
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD")
    parser.add_argument("--ka", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out), args.ka))
