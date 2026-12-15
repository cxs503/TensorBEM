#!/usr/bin/env python3
"""Benchmark runner for BEM-CAUSALITY-KRAMERS-KRONIG.

Tests the Kramers-Kronig causality consistency of floating-hemisphere radiation
coefficients computed by the TensorBEM 3-D BEM solver.

Physics
-------
A causal radiation-force pair (A(omega), B(omega)) must satisfy the hydrodynamic
Kramers-Kronig relations (Kotik & Mangulis 1962; Newman 1977, Marine Hydrodynamics,
ch. 6):

    B(omega) = -(2/pi) PV int_0^inf s^2 (A(s)-A_inf)/(s^2-omega^2) ds
    A(omega) - A_inf = (2/pi) PV int_0^inf B(s)/(s^2-omega^2) ds

The transform is applied to the BEM-computed (A, B) pair. A wrong Green function,
mis-set radiation condition, or irregular-frequency contamination shows up as a
pair of curves that cannot both come from one causal impulse response.

The gate is applied to:
  - max_added_mass_relative_error: must be < 5e-3 for exact causal pairs
  - max_damping_relative_error (offset-removed): the constant offset from the
    truncated high-frequency band is separated; the frequency-dependent shape
    residual must be < 1e-2 for exact causal pairs

For a panel solution, the tolerance is relaxed to 5% (0.05) because discretization
errors in A and B are expected to be larger than the transform floor.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Add TensorBEM source to path
# This file is at src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/run.py
# or TensorBEM/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/run.py
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent.parent

# Try multiple paths to find src/tensorbem
for candidate in [
    _SCRIPT_DIR.parent.parent,  # src/tensorbem (if file is in benchmarks/)
    _SCRIPT_DIR.parent,  # src (if file is directly in src/)
    _REPO_ROOT / "src",  # worktree layout
    _REPO_ROOT,  # cluster repo layout (file is at root)
]:
    if (candidate / "tensorbem").exists():
        TENSORBEM_SRC = candidate
        break
else:
    raise FileNotFoundError(f"TensorBEM source not found near {Path(__file__)}")

sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.causality import kkr_check
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

# --- Constants ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2 * math.pi * RADIUS**3 / 3  # Exact displaced volume
SUBDIVISIONS = 4  # 4 * 4**4 = 1024 panels
DEFAULT_KA_VALUES = [0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0]
REL_TOL = 0.05  # 5% tolerance for BEM solution


def _offset_removed_damping_residual(check) -> dict:
    """Separate the constant part of the KK damping residual from its shape.

    The truncated high-frequency band enters the KK integral with kernel
    s^2/(s^2-omega^2) -> 1, which is an additive constant in B. The constant
    is the mean residual; what is left is the part the sweep controls.
    """
    predicted = np.asarray(check.predicted_damping, dtype=float)
    measured = np.asarray(check.measured_damping, dtype=float)
    offset = predicted - measured
    constant = float(np.mean(offset))
    spread = float(np.max(np.abs(offset - constant)))
    scale = float(check.damping_scale)
    return {
        "constant_offset": constant,
        "constant_offset_relative": constant / scale if scale != 0 else 0.0,
        "shape_residual": spread / scale if scale != 0 else 0.0,
    }


def run_case(out_dir: Path, ka_values: list, panels: int):
    """Run the KKR causality benchmark for the floating hemisphere."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine subdivisions from panel count
    if panels == 1024:
        subdivisions = 4
    elif panels == 256:
        subdivisions = 3
    elif panels == 64:
        subdivisions = 2
    else:
        # Try to find subdivisions that give close to panels
        subdivisions = 0
        while 4 * (4 ** subdivisions) < panels:
            subdivisions += 1
        if 4 * (4 ** subdivisions) > panels * 1.5:
            subdivisions -= 1

    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    n_panels = len(mesh.faces)
    print(f"Mesh: {n_panels} panels (subdivisions={subdivisions})")

    # Run radiation sweep
    omega_values = []
    A33_values = []
    B33_values = []
    A11_values = []
    B11_values = []
    solve_times = []

    for ka in ka_values:
        nu = ka / RADIUS  # wavenumber
        omega = math.sqrt(GRAVITY * nu)
        omega_values.append(omega)

        print(f"  ka={ka:.2f} (omega={omega:.4f})...")
        t0 = time.time()

        ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
        result = solve_radiation_3d(
            mesh=mesh,
            nu=nu,
            modes=[0, 2],  # surge and heave
            density=DENSITY,
            gravity=GRAVITY,
            operators=ops,
        )

        dt = time.time() - t0
        solve_times.append(dt)

        A11_values.append(result.added_mass[0, 0])
        A33_values.append(result.added_mass[1, 1])
        B11_values.append(result.damping[0, 0])
        B33_values.append(result.damping[1, 1])

        print(f"    A11={A11_values[-1]:.4f}, A33={A33_values[-1]:.4f}")
        print(f"    B11={B11_values[-1]:.4f}, B33={B33_values[-1]:.4f}")
        print(f"    cond={result.condition_number:.2e}, res={result.relative_residual:.2e}")
        print(f"    solve_time={dt:.2f}s")

    omega_values = np.array(omega_values)
    A33_values = np.array(A33_values)
    B33_values = np.array(B33_values)
    A11_values = np.array(A11_values)
    B11_values = np.array(B11_values)

    # KKR check for heave (mode 2)
    print("\n--- KKR Causality Check (Heave) ---")
    check = kkr_check(omega_values, A33_values, B33_values)

    print(f"  Max damping relative error: {check.max_damping_relative_error:.2e}")
    print(f"  Max added mass relative error: {check.max_added_mass_relative_error:.2e}")
    print(f"  Added mass inf: {check.added_mass_inf:.4f}")
    print(f"  Tail coefficient: {check.tail_coefficient:.4f}")
    print(f"  Asymptote residual: {check.asymptote_relative_residual:.2e}")

    # Offset-removed damping residual
    shape = _offset_removed_damping_residual(check)
    print(f"\n  Offset-removed damping:")
    print(f"    Constant offset: {shape['constant_offset']:.4f}")
    print(f"    Constant offset relative: {shape['constant_offset_relative']:.2e}")
    print(f"    Shape residual: {shape['shape_residual']:.2e}")

    # KKR check for surge (mode 0)
    print("\n--- KKR Causality Check (Surge) ---")
    check_surge = kkr_check(omega_values, A11_values, B11_values)

    print(f"  Max damping relative error: {check_surge.max_damping_relative_error:.2e}")
    print(f"  Max added mass relative error: {check_surge.max_added_mass_relative_error:.2e}")
    print(f"  Added mass inf: {check_surge.added_mass_inf:.4f}")
    print(f"  Tail coefficient: {check_surge.tail_coefficient:.4f}")
    print(f"  Asymptote residual: {check_surge.asymptote_relative_residual:.2e}")

    shape_surge = _offset_removed_damping_residual(check_surge)
    print(f"\n  Offset-removed damping:")
    print(f"    Constant offset: {shape_surge['constant_offset']:.4f}")
    print(f"    Constant offset relative: {shape_surge['constant_offset_relative']:.2e}")
    print(f"    Shape residual: {shape_surge['shape_residual']:.2e}")

    # Determine pass/fail
    # For heave: check both raw damping error and offset-removed shape residual
    heave_pass = (
        check.max_damping_relative_error < REL_TOL
        and check.max_added_mass_relative_error < REL_TOL
        and shape["shape_residual"] < REL_TOL
    )
    surge_pass = (
        check_surge.max_damping_relative_error < REL_TOL
        and check_surge.max_added_mass_relative_error < REL_TOL
        and shape_surge["shape_residual"] < REL_TOL
    )
    all_pass = heave_pass and surge_pass

    # Write results
    results = {
        "mesh": {
            "panels": n_panels,
            "subdivisions": subdivisions,
            "radius": RADIUS,
        },
        "sweep": {
            "ka_values": [float(ka) for ka in ka_values],
            "omega_values": [float(w) for w in omega_values],
            "solve_times": [float(t) for t in solve_times],
            "total_solve_time": float(sum(solve_times)),
        },
        "heave": {
            "A33": [float(a) for a in A33_values],
            "B33": [float(b) for b in B33_values],
            "A33_dimless": [float(a / (DENSITY * EXACT_NABLA)) for a in A33_values],
            "B33_dimless": [float(b / (DENSITY * EXACT_NABLA)) for b in B33_values],
            "kkr": {
                "max_damping_relative_error": float(check.max_damping_relative_error),
                "max_added_mass_relative_error": float(check.max_added_mass_relative_error),
                "added_mass_inf": float(check.added_mass_inf),
                "tail_coefficient": float(check.tail_coefficient),
                "asymptote_relative_residual": float(check.asymptote_relative_residual),
                "offset_removed": {
                    "constant_offset": shape["constant_offset"],
                    "constant_offset_relative": shape["constant_offset_relative"],
                    "shape_residual": shape["shape_residual"],
                },
                "sample_omegas": [float(w) for w in check.sample_omegas],
                "measured_damping": [float(b) for b in check.measured_damping],
                "predicted_damping": [float(b) for b in check.predicted_damping],
                "measured_added_mass": [float(a) for a in check.measured_added_mass],
                "predicted_added_mass": [float(a) for a in check.predicted_added_mass],
            },
            "pass": bool(heave_pass),
        },
        "surge": {
            "A11": [float(a) for a in A11_values],
            "B11": [float(b) for b in B11_values],
            "A11_dimless": [float(a / (DENSITY * EXACT_NABLA)) for a in A11_values],
            "B11_dimless": [float(b / (DENSITY * EXACT_NABLA)) for b in B11_values],
            "kkr": {
                "max_damping_relative_error": float(check_surge.max_damping_relative_error),
                "max_added_mass_relative_error": float(check_surge.max_added_mass_relative_error),
                "added_mass_inf": float(check_surge.added_mass_inf),
                "tail_coefficient": float(check_surge.tail_coefficient),
                "asymptote_relative_residual": float(check_surge.asymptote_relative_residual),
                "offset_removed": {
                    "constant_offset": shape_surge["constant_offset"],
                    "constant_offset_relative": shape_surge["constant_offset_relative"],
                    "shape_residual": shape_surge["shape_residual"],
                },
                "sample_omegas": [float(w) for w in check_surge.sample_omegas],
                "measured_damping": [float(b) for b in check_surge.measured_damping],
                "predicted_damping": [float(b) for b in check_surge.predicted_damping],
                "measured_added_mass": [float(a) for a in check_surge.measured_added_mass],
                "predicted_added_mass": [float(a) for a in check_surge.predicted_added_mass],
            },
            "pass": bool(surge_pass),
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max {KKR damping, KKR added-mass, offset-removed damping shape} relative error",
        },
        "verdict": "PASS" if all_pass else "FAIL",
    }

    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {results_path}")

    # Write verdict
    verdict = {
        "mission_id": 32296,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "unit": "dimensionless (relative)",
            "value": REL_TOL,
            "source": "Kramers-Kronig identity (Kotik & Mangulis 1962; Newman 1977, Marine Hydrodynamics, ch. 6); exact causal pairs lock the transform to <1e-3 in tests/test_causality.py",
            "quantity": "max {KKR damping, KKR added-mass} relative error on the BEM hemisphere sweep",
        },
        "got": {
            "heave": {
                "max_damping_relative_error": float(check.max_damping_relative_error),
                "max_added_mass_relative_error": float(check.max_added_mass_relative_error),
                "offset_removed_shape_residual": shape["shape_residual"],
            },
            "surge": {
                "max_damping_relative_error": float(check_surge.max_damping_relative_error),
                "max_added_mass_relative_error": float(check_surge.max_added_mass_relative_error),
                "offset_removed_shape_residual": shape_surge["shape_residual"],
            },
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max {KKR damping, KKR added-mass} relative error on the BEM hemisphere sweep",
        },
        "repro_cmd": f"PYTHONPATH=src python3 src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/run.py --ka {' '.join(str(ka) for ka in ka_values)} --panels {panels}",
        "artifacts": [str(results_path)],
        "notes": f"Mesh: {n_panels} panels. Heave: damping_err={check.max_damping_relative_error:.2e}, mass_err={check.max_added_mass_relative_error:.2e}, shape_res={shape['shape_residual']:.2e}. Surge: damping_err={check_surge.max_damping_relative_error:.2e}, mass_err={check_surge.max_added_mass_relative_error:.2e}, shape_res={shape_surge['shape_residual']:.2e}. Total solve time: {sum(solve_times):.1f}s.",
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--ka", nargs="+", type=float, default=DEFAULT_KA_VALUES)
    parser.add_argument("--panels", type=int, default=1024)
    args = parser.parse_args()

    # Determine output directory
    if args.out is None:
        # Default: same directory as this script
        out_dir = _SCRIPT_DIR
    else:
        out_dir = Path(args.out)

    sys.exit(run_case(out_dir, args.ka, args.panels))
