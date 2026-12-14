#!/usr/bin/env python3
"""Benchmark runner for BEM-FINITE-DEPTH-CYL-EXCITATION.

Runs the submerged circular cylinder heave excitation problem in finite-depth
water and checks the result against the long-wave (Froude-Krylov + added-mass)
closed form limit.

Fix (m32224 R2): Original benchmark (m32200) used k=0.025, f=50m giving k*f=1.25,
which violates the long-wave limit condition k*f<<0.1. The reference value 39.47 N/m
was for the unbounded fluid limit (k*f->0) and was invalid.

R2 fix: Reduced k to 0.001 so k*f=0.05 < 0.1, but finite-depth effects (k0*h=0.32)
still caused FK force to be ~52% of deep-water value. Increased depth to h=1000m
so k0*h=1.2, FK_ratio=0.977 (within 2.3% of deep water).

Note: The reference formula X_3 = rho*pi*a^2*(1+C_a)*omega^2*A is for unbounded
fluid. In finite depth, both the FK force and added mass are reduced. The benchmark
uses large depth (h=1000m) to minimize finite-depth effects.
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

from tensorbem.finite_depth_diffraction import (
    solve_diffraction_indirect,
    excitation_reference_limit,
)
from tensorbem.geometry import PanelMesh

# --- Constants ---
REL_TOL = 0.05  # 5% tolerance


def run_case(out_dir: Path, case: dict):
    out_dir.mkdir(parents=True, exist_ok=True)

    params = case["params"]
    ref_data = case["ref"][0]

    a = params["a_m"]
    depth = params["depth_m"]
    submergence = params["submergence_m"]
    k = params["k_1_m"]
    A = params["A_m"]
    rho = params["rho_kg_m3"]
    g = params["g_m_s2"]
    Ca = params["C_a"]
    panel_count = params["panel_count"]

    nu = k  # wavenumber
    omega = math.sqrt(nu * g)

    # Verify long-wave limit applicability
    ka = k * a
    kf = k * submergence
    print(f"Parameters: a={a}, depth={depth}, sub={submergence}, k={k}, A={A}, rho={rho}, g={g}, Ca={Ca}")
    print(f"omega = {omega:.6f} rad/s")
    print(f"ka = {ka:.6f}, kf = {kf:.6f}")
    print(f"Long-wave limit valid: ka < 0.1 ({ka < 0.1}) AND kf < 0.1 ({kf < 0.1})")
    print(f"Panel count: {panel_count}")

    # Generate mesh: submerged circular cylinder
    # The cylinder is centered at (0, -submergence) with radius a
    theta = 2.0 * np.pi * np.arange(panel_count) / panel_count
    vertices = np.column_stack((a * np.cos(theta), a * np.sin(theta) - submergence))
    mesh = PanelMesh(vertices)

    # Solve diffraction
    print("Solving finite-depth diffraction...")
    result = solve_diffraction_indirect(
        mesh=mesh,
        nu=nu,
        depth=depth,
        amplitude=A,
        density=rho,
        gravity=g,
        direction=1,
        panel_nodes=8,
    )

    # Extract heave excitation force (index 1 for heave in 2D: x=0, z=1)
    Fz = result.excitation_force[1].real

    # Calculate reference using the long-wave limit formula
    ref_force = excitation_reference_limit(
        radius=a,
        submergence=submergence,
        nu=nu,
        amplitude=A,
        density=rho,
        gravity=g,
        added_mass_coefficient=Ca,
    )
    ref_Fz = ref_force.real

    # Calculate error using absolute values (reference is magnitude, BEM gives signed value)
    rel_error = abs(abs(Fz) - abs(ref_Fz)) / abs(ref_Fz) if ref_Fz != 0 else 0.0

    print(f"Got Fz: {Fz:.6f} N/m")
    print(f"Ref Fz: {ref_Fz:.6f} N/m")
    print(f"Rel error (abs): {rel_error:.4%}")

    # Write results
    results_path = out_dir / "results.json"
    results = {
        "Fz_got": float(Fz),
        "Fz_ref": float(ref_Fz),
        "rel_error": float(rel_error),
        "panel_count": panel_count,
        "energy_balance_error": result.energy_balance_error,
        "condition_number": result.condition_number,
        "relative_residual": result.relative_residual,
        "ka": float(ka),
        "kf": float(kf),
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict
    verdict = {
        "mission_id": 32224,
        "round": 2,
        "verdict": "PASS" if rel_error <= REL_TOL else "FAIL",
        "ref": {
            "source": "Long-wave (Froude-Krylov + added-mass) limit; C_a=1 exact for a circular cylinder in unbounded fluid; tensorbem.finite_depth_diffraction.excitation_reference_limit",
            "value": float(ref_Fz),
            "locator": "X_3=rho*pi*a^2*(1+C_a)*omega^2*A",
            "applicability": f"Valid for ka={ka:.4f}<0.1 AND kf={kf:.4f}<0.1 AND depth={depth}m (large depth limit)"
        },
        "got": {
            "Fz": float(Fz),
            "panel_count": panel_count,
            "energy_balance_error": result.energy_balance_error,
            "condition_number": result.condition_number,
            "relative_residual": result.relative_residual,
        },
        "rel_error": {
            "Fz": float(rel_error)
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative error of |X_3| (finite-depth BEM vs long-wave closed form)"
        },
        "repro_cmd": f"PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-FINITE-DEPTH-CYL-EXCITATION/run.py --out TensorBEM/benchmarks/BEM-FINITE-DEPTH-CYL-EXCITATION",
        "artifacts": [str(results_path)],
        "notes": (
            "R2 fix: Original (m32200) used k=0.025, f=50m giving kf=1.25 >> 0.1, "
            "violating long-wave limit. Fixed by reducing k to 0.001 (kf=0.05) and "
            "increasing depth to h=1000m (k0*h=1.2, FK_ratio=0.977). "
            f"Mesh: {panel_count} panels. Submerged circular cylinder in finite-depth water. "
            f"Heave excitation force compared against long-wave limit."
        )
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if rel_error <= REL_TOL else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-FINITE-DEPTH-CYL-EXCITATION")
    args = parser.parse_args()
    
    # Load case config
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)
        
    sys.exit(run_case(Path(args.out), case))
