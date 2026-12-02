#!/usr/bin/env python3
"""Benchmark runner for BEM-JOUKOWSKI-LIFT.

Runs the exterior-Neumann BEM lifting solver for a symmetric Joukowski airfoil
at multiple angles of attack and panel counts, then compares the lift coefficient
against the closed-form Kutta-Joukowski solution.
"""

import json
import math
import sys
from pathlib import Path

# Add the TensorBEM source to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "TensorBEM" / "TensorBEM" / "src"))

import numpy as np
from tensorbem.lifting import JoukowskiAirfoil, solve_lifting_flow

# Parameters
THICKNESS = 0.1
RADIUS = 1.0
ANGLES = [2.0, 4.0, 6.0]
PANEL_COUNTS = [32, 64, 128, 256]
SPEED = 1.0

# Reference values (from Joukowski 1909, Kutta-Joukowski)
# C_L = 2 * Gamma / (U * c), Gamma = 4 * pi * a * U * sin(alpha)
# a = transform_radius + thickness = 1.1
# c = 4.033333...
REF_VALUES = {
    2.0: 0.23921455,
    4.0: 0.47813766,
    6.0: 0.71647822,
}

TOLERANCE = 0.02  # 2% relative error

def run_case(alpha_deg: float, panels: int) -> dict:
    """Run a single case and return results."""
    foil = JoukowskiAirfoil(thickness=THICKNESS, transform_radius=RADIUS, alpha_deg=alpha_deg)
    result = solve_lifting_flow(foil, panels, vortex_fraction=0.25)
    
    exact_cl = foil.exact_lift_coefficient(SPEED)
    bem_cl = result.lift_coefficient_from_circulation
    
    # The solver returns lift_coefficient_from_circulation which is -2 * Gamma_ccw / (U * c)
    # The exact circulation is clockwise positive, so Gamma_ccw = -exact_circulation
    # Thus bem_cl should match exact_cl
    
    rel_error = abs(bem_cl - exact_cl) / abs(exact_cl) if exact_cl != 0 else abs(bem_cl)
    
    return {
        "alpha_deg": alpha_deg,
        "panels": panels,
        "bem_cl": bem_cl,
        "exact_cl": exact_cl,
        "rel_error": rel_error,
        "pass": rel_error <= TOLERANCE,
    }

def main():
    results = []
    for alpha in ANGLES:
        for panels in PANEL_COUNTS:
            res = run_case(alpha, panels)
            results.append(res)
            print(f"alpha={alpha:.1f} deg, panels={panels}: C_L={res['bem_cl']:.6f} (ref={res['exact_cl']:.6f}, err={res['rel_error']:.4%})")

    # Check 256 panel results against reference
    verdict = "PASS"
    notes = []
    for res in results:
        if res["panels"] == 256:
            if not res["pass"]:
                verdict = "FAIL"
                notes.append(f"alpha={res['alpha_deg']} deg: rel_error={res['rel_error']:.4%} > {TOLERANCE:.2%}")
    
    if verdict == "PASS":
        notes.append("All 256-panel cases within tolerance.")
    
    output = {
        "mission_id": "m28944",
        "round": 1,
        "verdict": verdict,
        "ref": REF_VALUES,
        "got": {str(r["alpha_deg"]): r["bem_cl"] for r in results if r["panels"] == 256},
        "rel_error": {str(r["alpha_deg"]): r["rel_error"] for r in results if r["panels"] == 256},
        "tolerance": TOLERANCE,
        "repro_cmd": "python run.py",
        "artifacts": ["benchmarks/BEM-JOUKOWSKI-LIFT/verdict.json"],
        "notes": "; ".join(notes),
    }
    
    output_path = Path(__file__).parent / "verdict.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"\nVerdict: {verdict}")
    print(f"Results saved to {output_path}")
    
    return output

if __name__ == "__main__":
    main()
