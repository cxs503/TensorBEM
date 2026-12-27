#!/usr/bin/env python3
"""Benchmark runner for BEM-CRACK-SIF-MODE-III.

Runs a convergence study for the centre-crack Mode-III SIF using Chebyshev
collocation BEM and compares against the Tada closed-form reference
K_III = tau * sqrt(pi * a).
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

from tensorbem.crack_sif import analytical_sif_mode3, solve_crack_sif_mode3

# --- Constants ---
DEFAULT_TAU = 50e6        # Pa (50 MPa)
DEFAULT_A = 0.01          # m (half crack length)
MU = 80e9                 # Pa (shear modulus, cancels out analytically)
N_TERMS = [16, 32, 64, 128]
REL_TOL = 0.01            # 1% tolerance for K_III

def run_case(out_dir: Path, tau: float, a: float):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reference SIF
    K_ref = analytical_sif_mode3(tau, a)
    print(f"Reference K_III (Tada): {K_ref:.6f} Pa*sqrt(m)")

    results = []
    errors = []
    n_term_vals = []

    for n in N_TERMS:
        print(f"Running n_terms={n}...")
        sif, coeffs, cod_x, cod, residual, cond = solve_crack_sif_mode3(
            tau=tau, a=a, mu=MU, n_terms=n
        )
        err = abs(sif - K_ref) / K_ref
        errors.append(err)
        n_term_vals.append(n)
        
        print(f"  K_III: {sif:.6f} (ref: {K_ref:.6f}, err: {err:.4%})")
        print(f"  Cond: {cond:.2e}, Residual: {residual:.2e}")
        
        results.append({
            "n_terms": n,
            "K_III_got": float(sif),
            "K_III_ref": float(K_ref),
            "rel_error": float(err),
            "condition_number": float(cond),
            "residual_l2": float(residual),
            "pass": bool(err <= REL_TOL)
        })

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "n_terms": N_TERMS,
            "K_ref": float(K_ref),
            "results": results
        }, f, indent=2)
    print(f"Results written to {results_path}")

    # Verdict: check if all meshes pass tolerance (error < 1%)
    finest = results[-1]
    finest_pass = finest["pass"]
    all_pass = all(r["pass"] for r in results)
    verdict_val = "PASS" if all_pass else "FAIL"
    
    verdict = {
        "mission_id": 35530,
        "round": 1,
        "verdict": verdict_val,
        "ref": {
            "K_III": float(K_ref),
            "source": "Tada, Paris & Irwin (2000) Eq. 2.1 (Mode III)",
            "formula": "K_III = tau * sqrt(pi * a)"
        },
        "got": {
            "K_III_finest": float(finest["K_III_got"]),
            "all_n_terms_pass_tol": all_pass
        },
        "rel_error": {
            "K_III_finest": float(finest["rel_error"]),
            "max_rel_error": float(max(r["rel_error"] for r in results))
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative error of K_III vs Tada et al. closed form"
        },
        "repro_cmd": f"PYTHONPATH=src python3 {Path(__file__).relative_to(REPO_ROOT)}",
        "artifacts": [str(results_path)],
        "notes": f"n_terms: {N_TERMS}. Finest K_III error {finest['rel_error']:.4%} {'<=' if finest_pass else '>'} {REL_TOL:.4%}. Verdict: {verdict_val}"
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if verdict_val == "PASS" else 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-CRACK-SIF-MODE-III")
    parser.add_argument("--tau", type=float, default=50.0)
    parser.add_argument("--a", type=float, default=0.01)
    args = parser.parse_args()
    
    sys.exit(run_case(Path(args.out), args.tau * 1e6, args.a))
