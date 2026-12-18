#!/usr/bin/env python3
"""Benchmark runner for BEM-CONE-INDENTATION.

Rigid conical indenter on elastic half-space: load P vs Sneddon (1965) closed form
P = (2/π) E* δ² tan(α)

The Boussinesq BIE-QP solver discretises the contact surface into N axisymmetric
ring elements with uniform pressure, enforces the conical displacement profile
w(r) = δ - r cot(α), and computes the total load P = Σ p_j · 2πξ_j · Δξ_j.

Graded against the Sneddon (1965) closed form which is a DIFFERENT formula from
the flat-punch case (tests the solver's ability to handle non-uniform displacement).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add TensorBEM source to path (remove any pre-existing tensorbem from other repos)
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    # Remove any pre-existing tensorbem from sys.path (e.g., from m22267)
    sys.path = [p for p in sys.path if 'm22267' not in p]
    sys.path.insert(0, str(TENSORBEM_SRC))

# Suppress integration warnings from ring_element_influence
import warnings
warnings.filterwarnings("ignore", category=Warning)

from tensorbem.boussinesq_halfspace import (
    solve_cone_punch,
)

# --- Default parameters (from case.json) ---
DEFAULT_DELTA = 1e-4          # m (penetration)
DEFAULT_E = 200e9             # Pa (Young's modulus)
DEFAULT_NU = 0.3              # Poisson's ratio
DEFAULT_ALPHA_DEG = 30.0      # Cone half-angle (degrees)
DEFAULT_MESH_LEVELS = [200, 400, 800]
REL_TOL = 0.01                # 1% tolerance for P


def run_case(out_dir: Path, delta: float, E: float, nu: float, alpha_deg: float,
             mesh_levels: list[int] | None = None) -> int:
    """Run the cone-punch benchmark and write results + verdict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if mesh_levels is None:
        mesh_levels = DEFAULT_MESH_LEVELS

    E_star = E / (1.0 - nu ** 2)
    alpha_rad = math.radians(alpha_deg)
    
    # Reference values
    P_ref = (2.0 / math.pi) * E_star * delta ** 2 * math.tan(alpha_rad)
    a_ref = (2.0 / math.pi) * delta * math.tan(alpha_rad)
    
    print(f"Reference P = {P_ref:.6f} N  (E* = {E_star:.6e} Pa)")
    print(f"Reference a = {a_ref:.6e} m")
    print(f"Parameters: δ={delta} m, E={E:.2e} Pa, ν={nu}, α={alpha_deg}°")
    print(f"Mesh levels: {mesh_levels}")
    print()

    results = []
    errors = []
    h_vals = []

    for n in mesh_levels:
        print(f"Running n={n} ring elements...")
        res = solve_cone_punch(E, nu, alpha_deg, delta, n_elements=n)
        err = abs(res.load_got - P_ref) / P_ref
        errors.append(err)
        h_vals.append(1.0 / n)  # characteristic element size ~ 1/n

        print(f"  P = {res.load_got:.6f} N  (ref: {P_ref:.6f}, err: {err:.4%})")
        print(f"  Cond: {res.condition_number:.2e},  Residual: {res.residual_l2:.2e}")

        results.append({
            "n_elements": n,
            "P_got": float(res.load_got),
            "P_ref": float(P_ref),
            "a_got": float(res.radius),
            "a_ref": float(a_ref),
            "rel_error": float(err),
            "condition_number": float(res.condition_number),
            "residual_l2": float(res.residual_l2),
            "pass": bool(err <= REL_TOL),
        })

    # Convergence rate (log-log slope)
    if len(errors) >= 2:
        log_h = np.log(np.array(h_vals))
        log_err = np.log(np.array(errors))
        slope, _ = np.polyfit(log_h, log_err, 1)
        conv_rate = float(slope)
        print(f"\nConvergence rate (log-log slope): {conv_rate:.4f}")
    else:
        conv_rate = 0.0

    # --- Write results.json ---
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "mesh_levels": mesh_levels,
            "P_ref": float(P_ref),
            "a_ref": float(a_ref),
            "E_star": float(E_star),
            "results": results,
            "convergence_rate": conv_rate,
        }, f, indent=2)
    print(f"\nResults written to {results_path}")

    # --- Verdict: check finest mesh ---
    finest = results[-1]
    finest_pass = finest["pass"]
    all_pass = all(r["pass"] for r in results)

    verdict_val = "PASS" if finest_pass else "FAIL"

    verdict = {
        "mission_id": 33065,
        "round": 1,
        "verdict": verdict_val,
        "ref": {
            "P": float(P_ref),
            "a": float(a_ref),
            "E_star": float(E_star),
            "source": "Sneddon, I.N. (1965) 'The relation between load and penetration in the axisymmetric Boussinesq problem for a punch of arbitrary profile', Int. J. Engng Sci. 3(1):47-57",
            "locator": "P = (2/π) E* δ² tan(α), a = (2/π) δ tan(α)",
        },
        "got": {
            "P_finest": float(finest["P_got"]),
            "a_finest": float(finest["a_got"]),
            "conv_rate": conv_rate,
            "all_meshes_pass_tol": all_pass,
        },
        "rel_error": {
            "P_finest": float(finest["rel_error"]),
            "conv_rate": conv_rate,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative error of load P (BEM QP vs Sneddon closed form)",
        },
        "repro_cmd": f"PYTHONPATH=src python3 {Path(__file__).relative_to(REPO_ROOT)} "
                     f"--delta {delta} --E {E} --nu {nu} --alpha-deg {alpha_deg} "
                     f"--ladder {' '.join(map(str, mesh_levels))}",
        "artifacts": [str(results_path)],
        "notes": (
            f"Mesh levels: {mesh_levels}. "
            f"Finest P error {finest['rel_error']:.4%} "
            f"{'<=' if finest_pass else '>'} {REL_TOL:.4%}. "
            f"Convergence rate {conv_rate:.4f}. "
            f"Verdict: {verdict_val}"
        ),
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if verdict_val == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BEM-CONE-INDENTATION benchmark")
    parser.add_argument("--delta", type=float, default=DEFAULT_DELTA, help="Penetration (m)")
    parser.add_argument("--E", type=float, default=DEFAULT_E, help="Young's modulus (Pa)")
    parser.add_argument("--nu", type=float, default=DEFAULT_NU, help="Poisson's ratio")
    parser.add_argument("--alpha-deg", type=float, default=DEFAULT_ALPHA_DEG, help="Cone half-angle (degrees)")
    parser.add_argument("--ladder", nargs="+", type=int, default=None,
                        help="Mesh levels (default: 200 400 800)")
    parser.add_argument("--out", default=str(
        REPO_ROOT / "benchmarks" / "BEM-CONE-INDENTATION"),
                        help="Output directory")
    args = parser.parse_args()

    sys.exit(run_case(
        Path(args.out),
        delta=args.delta,
        E=args.E,
        nu=args.nu,
        alpha_deg=args.alpha_deg,
        mesh_levels=args.ladder,
    ))
