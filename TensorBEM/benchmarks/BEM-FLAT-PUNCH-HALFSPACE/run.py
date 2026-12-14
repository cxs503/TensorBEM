#!/usr/bin/env python3
"""Benchmark runner for BEM-FLAT-PUNCH-HALFSPACE.

Rigid flat circular punch on elastic half-space: load P vs closed form
P = 2·E*·a·δ where E* = E/(1-ν²).

The Boussinesq BIE-QP solver discretises the punch surface into N axisymmetric
ring elements with uniform pressure, enforces uniform displacement δ, and
computes the total load P = Σ p_j · 2πξ_j · Δξ_j.

Graded against the flat-punch closed form (Johnson, Contact Mechanics, 1985,
Sec 3.3) which is a DIFFERENT formula from Hertz (tests the solver, not the
indenter gap).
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
    analytical_load,
    analytical_pressure,
    solve_flat_punch,
)

# --- Default parameters (from case.json) ---
DEFAULT_A = 0.005          # m (punch radius)
DEFAULT_DELTA = 1e-5       # m (penetration)
DEFAULT_E = 200e9          # Pa (Young's modulus)
DEFAULT_NU = 0.3           # Poisson's ratio
DEFAULT_MESH_LEVELS = [100, 200, 400]
REL_TOL = 0.02             # 2% tolerance for P


def run_case(out_dir: Path, a: float, delta: float, E: float, nu: float,
             mesh_levels: list[int] | None = None) -> int:
    """Run the flat-punch benchmark and write results + verdict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if mesh_levels is None:
        mesh_levels = DEFAULT_MESH_LEVELS

    # Reference load
    P_ref = analytical_load(E, nu, a, delta)
    E_star = E / (1.0 - nu ** 2)
    print(f"Reference P = {P_ref:.6f} N  (E* = {E_star:.6e} Pa)")
    print(f"Parameters: a={a} m, δ={delta} m, E={E:.2e} Pa, ν={nu}")
    print(f"Mesh levels: {mesh_levels}")
    print()

    results = []
    errors = []
    h_vals = []

    for n in mesh_levels:
        print(f"Running n={n} ring elements...")
        res = solve_flat_punch(E, nu, a, delta, n_elements=n)
        err = abs(res.load_got - P_ref) / P_ref
        errors.append(err)
        h_vals.append(1.0 / n)  # characteristic element size ~ 1/n

        print(f"  P = {res.load_got:.6f} N  (ref: {P_ref:.6f}, err: {err:.4%})")
        print(f"  Cond: {res.condition_number:.2e},  Residual: {res.residual_l2:.2e}")

        results.append({
            "n_elements": n,
            "P_got": float(res.load_got),
            "P_ref": float(P_ref),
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
        "mission_id": 32197,
        "round": 1,
        "verdict": verdict_val,
        "ref": {
            "P": float(P_ref),
            "E_star": float(E_star),
            "source": "Boussinesq (1885) half-space, rigid flat circular punch; "
                      "Johnson, Contact Mechanics, 1985, Sec 3.3",
            "locator": "P = 2*E*·a·δ, E* = E/(1-ν²)",
        },
        "got": {
            "P_finest": float(finest["P_got"]),
            "conv_rate": conv_rate,
            "all_meshes_pass_tol": all_pass,
        },
        "rel_error": {
            "P_finest": float(finest["rel_error"]),
            "conv_rate": conv_rate,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative error of load P (BEM QP vs flat-punch closed form)",
        },
        "repro_cmd": f"PYTHONPATH=src python3 {Path(__file__).relative_to(REPO_ROOT)} "
                     f"--a {a} --delta {delta} --E {E} --nu {nu} "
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
    parser = argparse.ArgumentParser(description="BEM-FLAT-PUNCH-HALFSPACE benchmark")
    parser.add_argument("--a", type=float, default=DEFAULT_A, help="Punch radius (m)")
    parser.add_argument("--delta", type=float, default=DEFAULT_DELTA, help="Penetration (m)")
    parser.add_argument("--E", type=float, default=DEFAULT_E, help="Young's modulus (Pa)")
    parser.add_argument("--nu", type=float, default=DEFAULT_NU, help="Poisson's ratio")
    parser.add_argument("--ladder", nargs="+", type=int, default=None,
                        help="Mesh levels (default: 100 200 400)")
    parser.add_argument("--out", default=str(
        REPO_ROOT / "benchmarks" / "BEM-FLAT-PUNCH-HALFSPACE"),
                        help="Output directory")
    args = parser.parse_args()

    sys.exit(run_case(
        Path(args.out),
        a=args.a,
        delta=args.delta,
        E=args.E,
        nu=args.nu,
        mesh_levels=args.ladder,
    ))
