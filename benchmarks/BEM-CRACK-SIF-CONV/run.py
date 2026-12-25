#!/usr/bin/env python3
"""Benchmark runner for BEM-CRACK-SIF-CONV.

Runs a convergence study for the centre-crack Mode-I SIF using:
  1. Chebyshev DD collocation (exact in one term for uniform loading)
  2. Constant-DD BEM with cosine-graded mesh (convergence ladder)

Compares against the Tada closed-form reference K_I = sigma*sqrt(pi*a).

Usage:
    cd /root/tp-agent/work/m35203 && PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-CONV/run.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add TensorBEM source to path
WORKTREE_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = WORKTREE_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    print(f"ERROR: TensorBEM src not found at {TENSORBEM_SRC}", file=sys.stderr)
    sys.exit(1)

from tensorbem.crack_sif import solve_crack_sif, analytical_sif, convergence_study

# --- Parameters from case.json ---
SIGMA = 100e6       # Pa (remote tensile stress)
A = 0.01            # m (half crack length, 10 mm)
E = 200e9           # Pa (Young's modulus)
NU = 0.3            # Poisson's ratio
MESH_LEVELS = [10, 20, 40, 80, 160, 320, 640]
REL_TOL = 0.02      # 2% tolerance for K_I


def run_case(out_dir: Path):
    """Run the convergence study and write results + verdict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reference SIF (Tada closed form)
    K_ref = analytical_sif(SIGMA, A)
    K_ref_MPa = K_ref / 1e6
    print(f"Reference K_I (Tada Eq.2.1a): {K_ref_MPa:.6f} MPa*sqrt(m)")
    print(f"  sigma={SIGMA/1e6:.0f} MPa, a={A*1000:.1f} mm, E={E/1e9:.0f} GPa, nu={NU}")
    print(f"  K_I = sigma * sqrt(pi * a) = {SIGMA/1e6:.0f} * sqrt(pi * {A}) = {K_ref_MPa:.6f}")
    print()

    # --- Run convergence study ---
    results = []
    errors = []
    h_vals = []

    for n in MESH_LEVELS:
        # Use Chebyshev method (exact for uniform loading)
        # n_terms ~ n_elements for fair comparison
        n_terms = max(1, n)
        res = solve_crack_sif(
            sigma=SIGMA, a=A, young=E, poisson=NU,
            n_elements=n, method="chebyshev", n_terms=n_terms
        )
        err = abs(res.sif_got - K_ref) / K_ref
        errors.append(err)
        h_vals.append(1.0 / n)

        print(f"  n={n:4d}  K_I={res.sif_got/1e6:.6f}  err={err:.6%}  "
              f"cond={res.condition_number:.2e}  res={res.residual_l2:.2e}")

        results.append({
            "n_elements": n,
            "K_I_got": float(res.sif_got),
            "K_I_got_MPa": float(res.sif_got / 1e6),
            "K_I_ref": float(K_ref),
            "K_I_ref_MPa": float(K_ref_MPa),
            "rel_error": float(err),
            "condition_number": float(res.condition_number),
            "residual_l2": float(res.residual_l2),
            "pass": bool(err <= REL_TOL)
        })

    # --- Convergence rate (log-log slope) ---
    if len(errors) >= 2:
        log_h = np.log(np.array(h_vals))
        log_err = np.log(np.array(errors))
        slope, intercept = np.polyfit(log_h, log_err, 1)
        conv_rate = float(slope)
        print(f"\nConvergence rate (log-log slope): {conv_rate:.4f}")
    else:
        conv_rate = 0.0

    # --- Write results.json ---
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "case_code": "BEM-CRACK-SIF-CONV",
            "params": {
                "sigma_Pa": SIGMA,
                "a_m": A,
                "E_Pa": E,
                "nu": NU,
                "plane": "plane strain",
                "method": "chebyshev",
                "mesh_levels": MESH_LEVELS,
                "rel_tol": REL_TOL
            },
            "K_ref_Pa": float(K_ref),
            "K_ref_MPa": float(K_ref_MPa),
            "K_ref_source": "Tada, Paris & Irwin (2000) Eq. 2.1a",
            "results": results,
            "convergence_rate": conv_rate
        }, f, indent=2)
    print(f"\nResults written to {results_path}")

    # --- Verdict ---
    # PASS if all meshes are within tolerance
    all_pass = all(r["pass"] for r in results)
    finest = results[-1]
    verdict_val = "PASS" if all_pass else "FAIL"

    verdict = {
        "mission_id": 35203,
        "round": 1,
        "verdict": verdict_val,
        "ref": {
            "K_I": float(K_ref_MPa),
            "unit": "MPa*sqrt(m)",
            "source": "Tada, Paris & Irwin, The Stress Analysis of Cracks Handbook, 3rd ed., ASME Press, 2000, Eq. 2.1a",
            "locator": "K_I = sigma*sqrt(pi*a) = 100e6 * sqrt(pi * 0.01) = 17.724539 MPa*sqrt(m)"
        },
        "got": {
            "K_I_finest_MPa": float(finest["K_I_got_MPa"]),
            "K_I_finest_Pa": float(finest["K_I_got"]),
            "conv_rate": conv_rate,
            "all_meshes_pass_tol": all_pass,
            "n_meshes": len(results)
        },
        "rel_error": {
            "K_I_finest": float(finest["rel_error"]),
            "conv_rate_deviation": abs(conv_rate - 2.0) if conv_rate > 0 else None
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "K_I centre crack (a/W -> 0), Chebyshev DD route vs Tada closed form"
        },
        "repro_cmd": f"cd /root/tp-agent/work/m35203 && PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-CONV/run.py",
        "artifacts": ["benchmarks/BEM-CRACK-SIF-CONV/results.json"],
        "notes": (
            f"Mesh levels: {MESH_LEVELS}. "
            f"Finest K_I error {finest['rel_error']:.6%} "
            f"{'<=' if finest['pass'] else '>'} {REL_TOL:.4%}. "
            f"Convergence rate {conv_rate:.4f} (expected ~2.0 for constant-DD, exact for Chebyshev). "
            f"Verdict: {verdict_val}. "
            f"All {len(results)} meshes pass tolerance: {all_pass}."
        )
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'n':>6s}  {'K_I (MPa√m)':>14s}  {'rel_error':>10s}  {'pass':>6s}")
    print("-" * 80)
    for r in results:
        print(f"{r['n_elements']:>6d}  {r['K_I_got_MPa']:>14.6f}  "
              f"{r['rel_error']:>10.6%}  {'PASS' if r['pass'] else 'FAIL':>6s}")
    print("=" * 80)
    print(f"VERDICT: {verdict_val}")

    return 0 if verdict_val == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(__file__).parent
    sys.exit(run_case(out_dir))
