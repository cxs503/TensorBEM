#!/usr/bin/env python3
"""Benchmark runner for BEM-CRACK-SIF-MODE-II.

Centre-crack Mode-II SIF under remote shear, infinite plate, plane strain.
DD-BEM (Chebyshev collocation + constant-DD) vs Tada closed form.

Usage:
    PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-MODE-II/run.py [--tau 50] [--a 10]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# TensorBEM path
BEM_ROOT = Path(__file__).resolve().parent.parent.parent / "TensorBEM"
sys.path.insert(0, str(BEM_ROOT / "src"))

from tensorbem.crack_sif import (
    analytical_sif_mode2,
    solve_crack_sif_mode2,
    convergence_study_mode2,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CASE_DIR = Path(__file__).resolve().parent
CASE_JSON = CASE_DIR / "case.json"
RESULTS_JSON = CASE_DIR / "results.json"
VERDICT_JSON = CASE_DIR / "verdict.json"
FIGURES_DIR = CASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def load_case() -> dict:
    with open(CASE_JSON) as f:
        return json.load(f)


def run_benchmark(
    tau_MPa: float = 50.0,
    a_mm: float = 10.0,
    E_GPa: float = 200.0,
    nu: float = 0.3,
) -> dict:
    """Run the full benchmark: Chebyshev solve + constant-DD convergence."""
    tau = tau_MPa * 1e6  # Pa
    a = a_mm * 1e-3  # m
    E = E_GPa * 1e9  # Pa

    # Reference
    K_ref = analytical_sif_mode2(tau, a)
    K_ref_MPa = K_ref / 1e6

    # --- Chebyshev collocation (primary route) ---
    result_cheb = solve_crack_sif_mode2(
        tau=tau, a=a, young=E, poisson=nu,
        method="chebyshev", n_terms=10,
    )
    K_cheb_MPa = result_cheb.sif_got / 1e6
    err_cheb_pct = result_cheb.error_pct

    # --- Constant-DD convergence ladder ---
    n_list = (40, 80, 160, 320, 640, 1280)
    conv_results = convergence_study_mode2(
        tau=tau, a=a, young=E, poisson=nu,
        n_list=n_list, method="constant", n_fit=5,
    )

    conv_data = []
    for cr in conv_results:
        conv_data.append({
            "n_elements": cr.n_elements,
            "K_II_MPa": cr.sif_got / 1e6,
            "error_pct": cr.error_pct,
            "sif_near_tip_MPa": cr.sif_near_tip / 1e6 if cr.sif_near_tip else None,
            "condition_number": cr.condition_number,
            "residual": cr.residual_l2,
        })

    # --- Generate figures ---
    # Figure 1: SIF convergence
    fig1_path = _plot_convergence(conv_data, K_ref_MPa)

    # Figure 2: Shear displacement profile (Chebyshev vs analytical)
    fig2_path = _plot_cod_profile(result_cheb, tau, a, E, nu)

    # --- Assemble results ---
    results = {
        "case_code": "BEM-CRACK-SIF-MODE-II",
        "params": {
            "tau_MPa": tau_MPa,
            "a_mm": a_mm,
            "E_GPa": E_GPa,
            "nu": nu,
            "plane": "strain",
        },
        "reference": {
            "K_II_MPa": K_ref_MPa,
            "formula": "K_II = tau * sqrt(pi * a)",
            "source": "Tada, Paris & Irwin (2000), Eq. 2.1a",
        },
        "chebyshev": {
            "K_II_MPa": K_cheb_MPa,
            "error_pct": err_cheb_pct,
            "n_terms": 10,
            "residual": result_cheb.residual_l2,
            "condition_number": result_cheb.condition_number,
        },
        "constant_dd_convergence": conv_data,
        "figures": [
            str(fig1_path),
            str(fig2_path),
        ],
    }

    return results


def _plot_convergence(conv_data: list, K_ref_MPa: float) -> Path:
    """Plot SIF convergence vs element count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_list = [d["n_elements"] for d in conv_data]
    K_list = [d["K_II_MPa"] for d in conv_data]
    err_list = [d["error_pct"] for d in conv_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: K_II vs n
    ax1.semilogx(n_list, K_list, "o-", color="#2196F3", label="BEM (constant-DD)")
    ax1.axhline(K_ref_MPa, color="red", linestyle="--", linewidth=1.5, label=f"Analytical ({K_ref_MPa:.6f})")
    ax1.set_xlabel("Number of elements")
    ax1.set_ylabel("K_II (MPa·√m)")
    ax1.set_title("Mode-II SIF Convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: error vs n
    ax2.semilogx(n_list, err_list, "s-", color="#FF9800", label="Relative error")
    ax2.axhline(2.0, color="green", linestyle="--", linewidth=1.5, label="Tolerance (2%)")
    ax2.set_xlabel("Number of elements")
    ax2.set_ylabel("Relative error (%)")
    ax2.set_title("Convergence Rate")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = FIGURES_DIR / "convergence.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_cod_profile(result, tau: float, a: float, E: float, nu: float) -> Path:
    """Plot shear displacement profile vs analytical."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e_prime = E / (1.0 - nu ** 2)

    # Analytical profile
    x_fine = np.linspace(-a * 0.999, a * 0.999, 400)
    cod_analytical = 4.0 * tau / e_prime * np.sqrt(np.clip(a ** 2 - x_fine ** 2, 0.0, None)) / 1e-6  # microns

    # BEM profile
    x_bem = result.cod_profile_x / 1e-3  # mm
    cod_bem = result.cod_profile_got / 1e-6  # microns

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_fine / 1e-3, cod_analytical, "r--", linewidth=2, label="Analytical")
    ax.plot(x_bem, cod_bem, "bo-", markersize=4, label="BEM (Chebyshev, n_terms=10)")
    ax.set_xlabel("Position x (mm)")
    ax.set_ylabel("Shear displacement D_x (μm)")
    ax.set_title(f"Mode-II Shear Displacement Profile (a={a*1000:.0f} mm, tau={tau/1e6:.0f} MPa)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = FIGURES_DIR / "cod_profile.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_verdict(results: dict) -> dict:
    """Compute PASS/FAIL verdict."""
    K_ref = results["reference"]["K_II_MPa"]
    K_cheb = results["chebyshev"]["K_II_MPa"]
    rel_error = abs(K_cheb - K_ref) / K_ref
    rel_tol = 0.02  # 2%

    # Check convergence: all constant-DD points should be within tolerance
    conv_pass = all(d["error_pct"] / 100.0 <= rel_tol for d in results["constant_dd_convergence"])

    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    return {
        "mission_id": "m33407",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "K_II_MPa": K_ref,
            "formula": "K_II = tau * sqrt(pi * a)",
            "source": "Tada, Paris & Irwin (2000), Eq. 2.1a",
        },
        "got": {
            "K_II_MPa": K_cheb,
            "method": "Chebyshev DD collocation",
            "n_terms": 10,
        },
        "rel_error": {
            "K_II": rel_error,
            "K_II_pct": rel_error * 100,
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "rel_tol_pct": rel_tol * 100,
        },
        "convergence_constant_dd": {
            "all_within_tolerance": conv_pass,
            "n_points": len(results["constant_dd_convergence"]),
        },
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-MODE-II/run.py --tau {results['params']['tau_MPa']} --a {results['params']['a_mm']}",
        "artifacts": [
            str(RESULTS_JSON),
            str(VERDICT_JSON),
        ] + results["figures"],
        "notes": f"Mode-II SIF benchmark: Chebyshev DD collocation gives {rel_error*100:.6f}% error vs Tada closed form. {'PASS' if verdict == 'PASS' else 'FAIL'} at 2% tolerance.",
    }


def main():
    parser = argparse.ArgumentParser(description="BEM-CRACK-SIF-MODE-II benchmark runner")
    parser.add_argument("--tau", type=float, default=50.0, help="Remote shear stress (MPa)")
    parser.add_argument("--a", type=float, default=10.0, help="Half crack length (mm)")
    parser.add_argument("--E", type=float, default=200.0, help="Young's modulus (GPa)")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    args = parser.parse_args()

    print(f"=== BEM-CRACK-SIF-MODE-II Benchmark ===")
    print(f"tau = {args.tau} MPa, a = {args.a} mm, E = {args.E} GPa, nu = {args.nu}")

    # Run benchmark
    results = run_benchmark(
        tau_MPa=args.tau,
        a_mm=args.a,
        E_GPa=args.E,
        nu=args.nu,
    )

    # Save results
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_JSON}")

    # Compute and save verdict
    verdict = compute_verdict(results)
    with open(VERDICT_JSON, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to {VERDICT_JSON}")

    # Print summary
    K_ref = results["reference"]["K_II_MPa"]
    K_cheb = results["chebyshev"]["K_II_MPa"]
    err = results["chebyshev"]["error_pct"]
    print(f"\n{'='*50}")
    print(f"Reference K_II = {K_ref:.8f} MPa√m")
    print(f"Chebyshev K_II = {K_cheb:.8f} MPa√m")
    print(f"Error = {err:.6f}%")
    print(f"Tolerance = 2.0%")
    print(f"Verdict: {verdict['verdict']}")
    print(f"{'='*50}")

    # Print convergence summary
    print(f"\nConstant-DD Convergence:")
    print(f"{'n':>6} {'K_II (MPa√m)':>14} {'Error (%)':>10} {'Cond#':>12}")
    for d in results["constant_dd_convergence"]:
        print(f"{d['n_elements']:>6} {d['K_II_MPa']:>14.8f} {d['error_pct']:>10.6f} {d['condition_number']:>12.2e}")


if __name__ == "__main__":
    main()
