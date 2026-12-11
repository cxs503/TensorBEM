#!/usr/bin/env python3
"""Run the BEM-CRACK-SIF-EDGE-CONV benchmark.

This script runs the constant-DD BEM convergence study for the single-edge
crack Mode-I SIF problem against the Tada closed-form reference.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

# Ensure the package is importable
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

from tensorbem.crack_sif import (
    analytical_edge_sif,
    edge_convergence_study,
    solve_edge_crack_sif,
)

# ---------------------------------------------------------------------------
# Benchmark parameters
# ---------------------------------------------------------------------------
SIGMA = 100.0e6       # 100 MPa remote tension
A = 0.01              # 10 mm crack length
YOUNG = 2.0e11        # 200 GPa (steel)
POISSON = 0.3
N_LIST = [10, 40, 160, 640]
N_FIT = 3             # number of tip elements for SIF extraction
METHOD = "constant"
REL_TOL = 0.05        # 5% tolerance

# ---------------------------------------------------------------------------
# Run the benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEM-CRACK-SIF-EDGE-CONV benchmark")
    parser.add_argument("--out", type=str, default="benchmarks/BEM-CRACK-SIF-EDGE-CONV", help="Output directory")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"BEM-CRACK-SIF-EDGE-CONV benchmark")
    print(f"  sigma = {SIGMA/1e6:.1f} MPa")
    print(f"  a     = {A*1e3:.1f} mm")
    print(f"  E     = {YOUNG/1e9:.1f} GPa")
    print(f"  nu    = {POISSON}")
    print(f"  method= {METHOD}")
    print(f"  n_fit = {N_FIT}")
    print(f"  K_ref = {analytical_edge_sif(SIGMA, A):.6f} Pa·sqrt(m)")
    print(f"  tol   = {REL_TOL*100:.1f}%")
    print()

    # Run convergence study
    results = edge_convergence_study(
        SIGMA, A, YOUNG, POISSON, N_LIST, METHOD, N_FIT
    )

    # Collect results
    got_values = []
    errors = []
    for r in results:
        got_values.append(r.sif_got)
        errors.append(r.error_pct)
        print(f"  n={r.n_elements:4d}: K={r.sif_got:.6f}, err={r.error_pct:.4f}%")

    # Check pass/fail
    all_pass = all(e < REL_TOL * 100 for e in errors)
    verdict = "PASS" if all_pass else "FAIL"
    print(f"\n  Verdict: {verdict}")

    # Compute convergence rate (log-log slope)
    n_arr = np.array(N_LIST, dtype=float)
    err_arr = np.array(errors, dtype=float)
    # Use the last two points for convergence rate
    if len(err_arr) >= 2 and err_arr[-1] > 0 and err_arr[-2] > 0:
        p = np.log(err_arr[-2] / err_arr[-1]) / np.log(n_arr[-1] / n_arr[-2])
    else:
        p = float('nan')
    print(f"  Convergence rate (last 2 levels): {p:.4f}")

    # Write results.json
    results_data = {
        "mission_id": "m31587",
        "benchmark_code": "BEM-CRACK-SIF-EDGE-CONV",
        "params": {
            "sigma_Pa": SIGMA,
            "a_m": A,
            "E_Pa": YOUNG,
            "poisson": POISSON,
            "method": METHOD,
            "n_fit": N_FIT,
            "mesh_levels": N_LIST,
        },
        "ref": {
            "K_I_exact": analytical_edge_sif(SIGMA, A),
            "unit": "Pa*m^0.5",
            "source": "Tada, Paris & Irwin (2000), Eq. 2.1a with F(0)=1.12",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
        },
        "results": [
            {
                "n_elements": r.n_elements,
                "K_I_got": r.sif_got,
                "error_pct": r.error_pct,
                "pass": r.error_pct < REL_TOL * 100,
            }
            for r in results
        ],
        "convergence_rate": p,
        "verdict": verdict,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"\n  Results written to {out_dir / 'results.json'}")

if __name__ == "__main__":
    main()
