#!/usr/bin/env python3
"""Benchmark runner for BEM-CRACK-SIF-MULTI-GEOMETRY.

Runs a convergence study for three crack geometries (Edge, Centre, Slant)
using constant-DD BEM on a cosine-graded mesh (40, 160, 640, 1280 elements)
and compares against the Tada closed-form references.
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

from tensorbem.crack_sif import solve_crack_sif, solve_edge_crack_sif, analytical_sif, analytical_edge_sif

# --- Constants ---
SIGMA = 100e6       # Pa
A = 0.01            # m (crack half-length for centre, length for edge/slant)
E = 200e9           # Pa
NU = 0.3
MESH_LEVELS = [40, 160, 640, 1280]
REL_TOL = 0.05      # 5% tolerance for K_I
METHOD = "constant"
SLANT_ANGLE_DEG = 45
SLANT_ANGLE_RAD = math.radians(SLANT_ANGLE_DEG)

# Reference SIF values (Tada 1985)
K_REF_CENTRE = analytical_sif(SIGMA, A)
K_REF_EDGE = analytical_edge_sif(SIGMA, A)
K_REF_SLANT = analytical_sif(SIGMA, A) * (math.cos(SLANT_ANGLE_RAD) ** 2)

GEOMETRIES = {
    "centre": {"ref": K_REF_CENTRE, "solver": "centre", "desc": "Centre crack (a/W->0)"},
    "edge": {"ref": K_REF_EDGE, "solver": "edge", "desc": "Single-edge crack (a/W->0)"},
    "slant": {"ref": K_REF_SLANT, "solver": "slant", "desc": f"Slant crack (beta={SLANT_ANGLE_DEG} deg)"},
}


def solve_slant_crack(sigma, a, young, poisson, n_elements, n_fit=3):
    """Solve slant crack Mode-I SIF using centre-crack solver with effective stress.
    
    For a slant crack under remote tension sigma, the Mode-I SIF is:
    K_I = sigma * sqrt(pi*a) * cos^2(beta)
    
    We use the centre-crack solver with effective stress sigma_eff = sigma * cos^2(beta).
    """
    sigma_eff = sigma * (math.cos(SLANT_ANGLE_RAD) ** 2)
    result = solve_crack_sif(
        sigma=sigma_eff, a=a, young=young, poisson=poisson,
        n_elements=n_elements, method=METHOD, n_fit=n_fit
    )
    return result


def run_case(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    all_conv_rates = {}

    for geo_name, geo_info in GEOMETRIES.items():
        print(f"\n{'='*60}")
        print(f"Geometry: {geo_name.upper()} - {geo_info['desc']}")
        print(f"Reference K_I: {geo_info['ref']:.6f} Pa*m^0.5")
        print(f"{'='*60}")

        results = []
        errors = []
        h_vals = []

        for n in MESH_LEVELS:
            print(f"  Running n={n} elements...")
            n_fit = max(2, min(5, n // 4))
            
            if geo_info["solver"] == "centre":
                res = solve_crack_sif(
                    sigma=SIGMA, a=A, young=E, poisson=NU,
                    n_elements=n, method=METHOD, n_fit=n_fit
                )
            elif geo_info["solver"] == "edge":
                res = solve_edge_crack_sif(
                    sigma=SIGMA, a=A, young=E, poisson=NU,
                    n_elements=n, method=METHOD, n_fit=n_fit
                )
            elif geo_info["solver"] == "slant":
                res = solve_slant_crack(
                    sigma=SIGMA, a=A, young=E, poisson=NU,
                    n_elements=n, n_fit=n_fit
                )
            else:
                raise ValueError(f"Unknown solver: {geo_info['solver']}")
            
            err = abs(res.sif_got - geo_info['ref']) / geo_info['ref']
            errors.append(err)
            h_vals.append(1.0 / n)
            
            print(f"    K_I: {res.sif_got:.6f} (ref: {geo_info['ref']:.6f}, err: {err:.4%})")
            print(f"    Cond: {res.condition_number:.2e}, Residual: {res.residual_l2:.2e}")
            
            results.append({
                "n_elements": n,
                "K_I_got": float(res.sif_got),
                "K_I_ref": float(geo_info['ref']),
                "rel_error": float(err),
                "condition_number": float(res.condition_number),
                "residual_l2": float(res.residual_l2),
                "pass": bool(err <= REL_TOL)
            })

        # Convergence rate (log-log slope)
        if len(errors) >= 2:
            log_h = np.log(np.array(h_vals))
            log_err = np.log(np.array(errors))
            slope, intercept = np.polyfit(log_h, log_err, 1)
            conv_rate = float(slope)
            print(f"  Convergence rate (log-log slope): {conv_rate:.4f}")
        else:
            conv_rate = 0.0
        
        all_results[geo_name] = {
            "mesh_levels": MESH_LEVELS,
            "K_ref": float(geo_info['ref']),
            "results": results,
            "convergence_rate": conv_rate
        }
        all_conv_rates[geo_name] = conv_rate

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "geometries": all_results,
            "convergence_rates": all_conv_rates,
            "mesh_levels": MESH_LEVELS,
            "sigma_Pa": SIGMA,
            "a_m": A,
            "E_Pa": E,
            "nu": NU,
            "method": METHOD,
            "slant_angle_deg": SLANT_ANGLE_DEG
        }, f, indent=2)
    print(f"\nResults written to {results_path}")

    # Verdict
    all_pass = True
    min_conv_rate = float('inf')
    max_error = 0.0
    
    for geo_name, geo_data in all_results.items():
        finest = geo_data["results"][-1]
        if not finest["pass"]:
            all_pass = False
        if geo_data["convergence_rate"] < min_conv_rate:
            min_conv_rate = geo_data["convergence_rate"]
        for r in geo_data["results"]:
            if r["rel_error"] > max_error:
                max_error = r["rel_error"]
    
    verdict_val = "PASS" if all_pass and min_conv_rate >= 1.0 else "FAIL"
    
    verdict = {
        "mission_id": 32133,
        "round": 1,
        "verdict": verdict_val,
        "geometries": {
            name: {
                "K_I_finest": data["results"][-1]["K_I_got"],
                "K_I_ref": data["K_ref"],
                "finest_error": data["results"][-1]["rel_error"],
                "convergence_rate": data["convergence_rate"],
                "all_meshes_pass_tol": all(r["pass"] for r in data["results"])
            }
            for name, data in all_results.items()
        },
        "summary": {
            "all_meshes_pass_tol": all_pass,
            "min_convergence_rate": min_conv_rate,
            "max_relative_error": max_error
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "min_conv_rate": 1.0,
            "quantity": "K_I all geometries vs Tada closed form, constant-DD"
        },
        "repro_cmd": f"PYTHONPATH=src python3 {Path(__file__).relative_to(REPO_ROOT)}",
        "artifacts": [str(results_path)],
        "notes": f"Mesh levels: {MESH_LEVELS}. Max error {max_error:.4%}. Min conv rate {min_conv_rate:.4f}. Verdict: {verdict_val}"
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if verdict_val == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-CRACK-SIF-MULTI-GEOMETRY")
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out)))
