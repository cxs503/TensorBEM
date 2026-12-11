#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-DIFF.

Runs the floating hemisphere head-on diffraction problem at ka=0.5, 1.0, 2.0
and checks the excitation forces (Fx, Fz) against the Hulme (1982) reference.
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
    solve_diffraction_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation

# --- Constants ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
WAVE_ANGLE = 0.0
SUBDIVISIONS = 4  # 4 * 4**4 = 1024 panels
REF_TERMS = 144
REF_QUAD_ORDER = 288
REL_TOL = 0.03    # 3% tolerance


def run_case(out_dir: Path, ka_values: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load case config
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)
    ref_data = {r["ka"]: r for r in case["ref"]}

    # Generate mesh once (frequency independent)
    mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
    n_panels = len(mesh.faces)
    print(f"Mesh: {n_panels} panels, subdivisions={SUBDIVISIONS}")

    results = []
    all_pass = True

    for ka in ka_values:
        # `nu` is the wavenumber k: the solver forms omega = sqrt(g*nu) and the
        # deep-water dispersion omega^2 = g k gives nu = k = ka/a.
        nu = ka / RADIUS
        print(f"Running ka={ka:.2f} (nu={nu:.4f})...")

        # Solve diffraction for head-on waves (wave_angle=0)
        ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
        result = solve_diffraction_3d(
            mesh=mesh,
            nu=nu,
            amplitude=WAVE_AMP,
            wave_angle=WAVE_ANGLE,
            density=DENSITY,
            gravity=GRAVITY,
            operators=ops,
        )

        # Extract excitation forces (Fx is index 0, Fz is index 2)
        Fx = result.excitation_force[0].real
        Fz = result.excitation_force[2].real

        # Normalize: F / (rho * g * A * a^2)
        Fx_norm = Fx / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)
        Fz_norm = Fz / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)

        # Get reference
        ref = hulme_hemisphere_radiation(
            ka, radius=RADIUS, amplitude=WAVE_AMP,
            density=DENSITY, gravity=GRAVITY,
            n_terms=REF_TERMS, quad_order=REF_QUAD_ORDER
        )
        ref_Fx = ref.excitation_force_x.real / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)
        ref_Fz = ref.excitation_force_z.real / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)

        # Calculate errors
        err_Fx = abs(Fx_norm - ref_Fx) / abs(ref_Fx) if ref_Fx != 0 else 0.0
        err_Fz = abs(Fz_norm - ref_Fz) / abs(ref_Fz) if ref_Fz != 0 else 0.0

        print(f"  Fx: {Fx_norm:.6f} (ref: {ref_Fx:.6f}, err: {err_Fx:.4%})")
        print(f"  Fz: {Fz_norm:.6f} (ref: {ref_Fz:.6f}, err: {err_Fz:.4%})")

        if err_Fx > REL_TOL or err_Fz > REL_TOL:
            all_pass = False
            print(f"  FAIL: error > {REL_TOL:.4%}")

        results.append({
            "ka": float(ka),
            "Fx_norm": float(Fx_norm),
            "Fz_norm": float(Fz_norm),
            "ref_Fx": float(ref_Fx),
            "ref_Fz": float(ref_Fz),
            "err_Fx": float(err_Fx),
            "err_Fz": float(err_Fz),
            "pass_Fx": bool(err_Fx <= REL_TOL),
            "pass_Fz": bool(err_Fz <= REL_TOL)
        })

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict
    verdict = {
        "mission_id": 31568,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "source": "Hulme (1982) J. Fluid Mech. 121:443-463, wave-free multipole expansion, n_terms=144, quad_order=288",
            "values": ref_data
        },
        "got": {r["ka"]: {"Fx_norm": r["Fx_norm"], "Fz_norm": r["Fz_norm"]} for r in results},
        "rel_error": {r["ka"]: {"Fx": r["err_Fx"], "Fz": r["err_Fz"]} for r in results},
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "Fx and Fz excitation forces vs Hulme (1982) multipole, ka=0.5/1.0/2.0"
        },
        "repro_cmd": f"PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-DIFF/run.py --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-DIFF --ka 0.5 1.0 2.0",
        "artifacts": [str(results_path)],
        "notes": f"Mesh: {n_panels} panels. All ka values checked against Hulme (1982) reference. Driver uses solve_diffraction_3d with head-on waves (wave_angle=0). Excitation forces normalized by rho*g*A*a^2."
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-DIFF")
    parser.add_argument("--ka", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out), args.ka))
