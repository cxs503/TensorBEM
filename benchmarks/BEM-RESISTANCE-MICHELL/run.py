#!/usr/bin/env python3
"""Benchmark runner for BENCH-BEM-RESISTANCE-MICHELL.

Computes Michell wave resistance for a Wigley hull form at multiple speeds,
compares with reference Ct=0.005 at U=3.0, and writes results.json + verdict.json.

Usage:
    PYTHONPATH=src python3 benchmarks/BEM-RESISTANCE-MICHELL/run.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tensorbem.michell import (
    DEFAULT_DENSITY,
    DEFAULT_GRAVITY,
    wigley_panels,
    wave_resistance_from_panels_canonical,
)
from tensorbem.wigley import michell_wave_resistance_canonical


def froude_number(U: float, L: float, g: float = DEFAULT_GRAVITY) -> float:
    """Fn = U / sqrt(g L)."""
    return U / math.sqrt(g * L)


def resistance_coefficient(Rw: float, U: float, L: float, T: float, rho: float = DEFAULT_DENSITY) -> float:
    """Ct = Rw / (0.5 * rho * U^2 * L * T)."""
    return Rw / (0.5 * rho * U**2 * L * T)


def run_benchmark(output_dir: str | Path = "benchmarks/BEM-RESISTANCE-MICHELL") -> dict:
    """Run the Michell resistance benchmark."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load case spec
    case_path = output_dir / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    L = case["geometry"]["L"]
    B = case["geometry"]["B"]
    T = case["geometry"]["T"]
    speeds = case["speed"]
    rho = case["fluid"]["rho"]
    g = case["fluid"]["g"]
    ref_Ct = case["ref"]["value"]
    rel_tol = case["tolerance"]["rel_tol"]
    panel_levels = case["panel_levels"]

    # Reference Ct at U=3.0 (from closed-form Michell)
    U_ref = 3.0
    Rw_ref = michell_wave_resistance_canonical(L, B, T, U_ref)
    Ct_ref_computed = resistance_coefficient(Rw_ref, U_ref, L, T, rho)

    results = {
        "case": "BENCH-BEM-RESISTANCE-MICHELL",
        "hull": {
            "form": "Wigley parabolic",
            "L": L,
            "B": B,
            "T": T,
            "Cb": 4.0 / 9.0,
            "L_over_B": L / B,
            "B_over_T": B / T,
        },
        "fluid": {"rho": rho, "g": g},
        "reference": {
            "Ct_at_U3": ref_Ct,
            "computed_Ct_at_U3": Ct_ref_computed,
            "computed_Rw_at_U3": Rw_ref,
            "rel_error_vs_spec": abs(Ct_ref_computed - ref_Ct) / ref_Ct,
        },
        "speed_cases": [],
        "panel_convergence": [],
    }

    # Run speed sweep
    for U in speeds:
        # Closed-form Michell resistance
        Rw = michell_wave_resistance_canonical(L, B, T, U)
        Ct = resistance_coefficient(Rw, U, L, T, rho)
        Fn = froude_number(U, L)

        # Only check against reference at U=3.0 (the reference speed)
        if U == U_ref:
            rel_error = abs(Ct - ref_Ct) / ref_Ct if ref_Ct != 0 else float("inf")
            passed = rel_error <= rel_tol
        else:
            rel_error = None
            passed = None  # Not checked against reference at other speeds

        case_result = {
            "speed": U,
            "froude_number": Fn,
            "Rw": Rw,
            "Ct": Ct,
            "reference_Ct": ref_Ct if U == U_ref else None,
            "rel_error": rel_error,
            "checked": U == U_ref,
            "passed": passed,
        }
        results["speed_cases"].append(case_result)

    # Panel convergence study at U=3.0
    U_conv = 3.0
    for n_x, n_z in panel_levels:
        panels = wigley_panels(L, B, T, n_x=n_x, n_z=n_z, rule="gauss")
        Rw = wave_resistance_from_panels_canonical(panels, U_conv, T)
        Ct = resistance_coefficient(Rw, U_conv, L, T, rho)
        rel_error = abs(Ct - Ct_ref_computed) / Ct_ref_computed if Ct_ref_computed != 0 else float("inf")

        conv_result = {
            "n_x": n_x,
            "n_z": n_z,
            "panel_count": n_x * n_z,
            "Rw": Rw,
            "Ct": Ct,
            "reference_Ct": Ct_ref_computed,
            "rel_error": rel_error,
        }
        results["panel_convergence"].append(conv_result)

    # Compute GCI for panel convergence
    if len(results["panel_convergence"]) >= 3:
        fine = results["panel_convergence"][-1]
        medium = results["panel_convergence"][-2]
        coarse = results["panel_convergence"][-3]

        e_fine = abs(fine["Ct"] - medium["Ct"])
        e_medium = abs(medium["Ct"] - coarse["Ct"])

        if e_fine > 1e-30 and e_medium > 1e-30:
            r = 2.0  # refinement ratio
            p = math.log(e_medium / e_fine) / math.log(r)
            GCI_fine = 1.25 * e_fine / (r**p - 1.0) if r**p != 1.0 else 0.0
        else:
            p = None
            GCI_fine = 0.0

        results["panel_convergence_gci"] = {
            "observed_order": p,
            "GCI_fine": GCI_fine,
            "fine_Ct": fine["Ct"],
        }

    # Overall verdict: check U=3.0 Ct against reference
    ref_case = [c for c in results["speed_cases"] if c["checked"]][0]
    panel_converged = all(
        c["rel_error"] <= rel_tol for c in results["panel_convergence"]
    )

    results["verdict"] = {
        "reference_Ct_check_passed": ref_case["passed"],
        "panel_convergence_passed": panel_converged,
        "overall": ref_case["passed"] and panel_converged,
        "tolerance": rel_tol,
        "summary": (
            f"Reference Ct check at U=3.0: {'PASS' if ref_case['passed'] else 'FAIL'} "
            f"(computed={ref_case['Ct']:.6f}, reference={ref_Ct}, rel_error={ref_case['rel_error']:.2%}). "
            f"Panel convergence: {'PASS' if panel_converged else 'FAIL'}."
        ),
    }

    # Write results
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Write verdict
    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump({
            "case": "BENCH-BEM-RESISTANCE-MICHELL",
            "verdict": "PASS" if results["verdict"]["overall"] else "FAIL",
            "details": results["verdict"],
            "summary": results["verdict"]["summary"],
        }, f, indent=2)

    print(f"Results written to {results_path}")
    print(f"Verdict: {'PASS' if results['verdict']['overall'] else 'FAIL'}")
    print(f"Summary: {results['verdict']['summary']}")

    return results


if __name__ == "__main__":
    run_benchmark()
