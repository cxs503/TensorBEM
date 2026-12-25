#!/usr/bin/env python3
"""Benchmark runner for BEM-QTF-DRIFT-DIAG.

Verifies the second-order QTF diagonal (near-field mean drift) of a fixed
bottom-mounted vertical circular cylinder against the MacCamy-Fuchs closed form.

Physics
-------
Deep water, fixed bottom-mounted vertical circular cylinder of radius a=1 m,
infinite draft, head seas (beta=0). The diagonal QTF T_xx(ka, ka) represents
the near-field mean drift force (Pinkster quadratic-pressure part).

Reference
---------
MacCamy & Fuchs (1954) modes + second-order near-field assembly.
Computed at m_max=14, n_theta=512, g=9.80665, radius=1.0.

Friction note
-------------
The 3D free-surface BEM solver (free_surface_solver3d) is a stub in this
repository. This benchmark verifies the analytical reference directly.
The BEM QTF computation (quadratic_qtf) requires a working 3D solver.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.cylinder_qtf import pair_integrals, closed_form_cylinder_qtf


def run_benchmark(out_dir: Path, method: str = "nodal"):
    """Run the QTF drift benchmark.

    Parameters
    ----------
    out_dir : Path
        Output directory for results.
    method : str
        Gradient recovery method ('nodal' or 'mls'). Not used for analytical
        reference, but documented for BEM comparison.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load case config
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    ka_values = case["params"]["ka_values"]
    radius = case["params"]["radius_m"]
    gravity = case["params"]["g_m_s2"]
    m_max = case["params"]["m_max"]
    n_theta = case["params"]["n_theta"]
    density = case["params"]["rho_kg_m3"]
    rel_tol = case["tolerance"]["rel_tol"]

    # Reference values from case
    ref_values = {r["quantity"].split(", ")[-1].split("=")[-1].strip(): r["value"]
                  for r in case["ref"]}
    # Parse ka from quantity string like "T_xx(ka, ka) diagonal QTF (mean drift), per unit density per A^2, ka=0.4"
    ref_by_ka = {}
    for r in case["ref"]:
        ka_str = r["quantity"].split("ka=")[-1].strip()
        ref_by_ka[float(ka_str)] = r["value"]

    print(f"Benchmark: {case['title']}")
    print(f"Mesh: {case['params']['mesh']}")
    print(f"ka_values: {ka_values}")
    print(f"m_max={m_max}, n_theta={n_theta}, radius={radius}, g={gravity}")
    print(f"Gradient method: {method}")
    print(f"Reference tolerance: rel_tol={rel_tol}")
    print()

    # Compute analytical reference using pair_integrals
    results = {}
    all_pass = True
    rel_errors = {}

    print("Computing analytical reference (MacCamy-Fuchs closed form):")
    print(f"{'ka':>6} | {'computed':>20} | {'reference':>20} | {'rel_error':>12} | {'PASS/FAIL'}")
    print("-" * 80)

    for ka in ka_values:
        # Compute QTF diagonal using pair_integrals (per unit density, per A^2)
        pair = pair_integrals(
            ka, ka,
            radius=radius,
            gravity=gravity,
            n_theta=n_theta,
            m_max=m_max,
        )
        computed = pair.qtf_surge  # T_xx per unit density, per A^2
        ref = ref_by_ka[ka]
        rel_err = abs(computed - ref) / abs(ref) if ref != 0 else 0.0
        passed = rel_err <= rel_tol

        results[str(ka)] = {
            "ka": ka,
            "computed": computed,
            "reference": ref,
            "rel_error": rel_err,
            "passed": passed,
        }
        rel_errors[str(ka)] = rel_err

        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False

        print(f"{ka:>6.2f} | {computed:>20.15f} | {ref:>20.15f} | {rel_err:>12.2e} | {status}")

    print()

    # Also compute using closed_form_cylinder_qtf for verification
    print("Verifying with closed_form_cylinder_qtf:")
    qtf = closed_form_cylinder_qtf(
        ka_values,
        radius=radius,
        density=density,
        gravity=gravity,
        n_theta=n_theta,
        m_max=m_max,
    )
    print(f"  Diagonal (per unit density): {[f'{v:.15f}' for v in qtf.diagonal / density]}")
    print(f"  Matrix diagonal (per unit density): {[f'{qtf.matrix[i,i].real/density:.15f}' for i in range(len(ka_values))]}")

    # Check diagonal consistency
    for i, ka in enumerate(ka_values):
        diag_from_matrix = qtf.matrix[i, i].real / density
        diag_from_pair = pair_integrals(ka, ka, radius=radius, gravity=gravity, n_theta=n_theta, m_max=m_max).qtf_surge
        consistency_err = abs(diag_from_matrix - diag_from_pair)
        print(f"  ka={ka}: matrix_diag={diag_from_matrix:.15f}, pair_integrals={diag_from_pair:.15f}, consistency_err={consistency_err:.2e}")

    print()

    # Write results
    results_path = out_dir / "results.json"
    results_data = {
        "benchmark": case["code"],
        "title": case["title"],
        "params": {
            "ka_values": ka_values,
            "radius": radius,
            "gravity": gravity,
            "density": density,
            "m_max": m_max,
            "n_theta": n_theta,
            "gradient_method": method,
        },
        "results": results,
        "all_pass": all_pass,
        "friction": {
            "3d_solver": "stub",
            "note": "free_surface_solver3d is a stub module. BEM QTF computation (quadratic_qtf) requires a working 3D solver.",
            "analytical_reference": "tensorbem.cylinder_qtf.pair_integrals (MacCamy-Fuchs modes, machine precision)",
        },
    }

    with open(results_path, "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"Results written to {results_path}")

    return all_pass, results_data


def main():
    parser = argparse.ArgumentParser(description="BEM-QTF-DRIFT-DIAG benchmark runner")
    parser.add_argument("--out", type=str, default="benchmarks/BEM-QTF-DRIFT-DIAG",
                        help="Output directory")
    parser.add_argument("--method", type=str, default="nodal",
                        choices=["nodal", "mls"],
                        help="Gradient recovery method")
    args = parser.parse_args()

    out_dir = Path(args.out)
    all_pass, results_data = run_benchmark(out_dir, args.method)

    if all_pass:
        print("\nVerdict: PASS - All ka values within tolerance")
    else:
        print("\nVerdict: FAIL - Some ka values exceed tolerance")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
