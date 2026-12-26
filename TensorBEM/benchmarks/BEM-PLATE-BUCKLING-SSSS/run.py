#!/usr/bin/env python3
"""Run BEM-PLATE-BUCKLING-SSSS benchmark.

Generates results.json and verdict.json by comparing TensorBEM Rayleigh-Ritz
solutions against Timoshenko closed-form K values for a/b ∈ {1.0, 1.5, 2.0}.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

# Add TensorBEM src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorbem.plate_buckling import analytical_K, solve_plate_buckling

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results.json"
VERDICT_FILE = BASE_DIR / "verdict.json"

# Plate parameters
E = 210e9  # Pa
nu = 0.3
thickness = 0.01  # m
D = E * thickness ** 3 / (12.0 * (1.0 - nu ** 2))

# Aspect ratios and truncation levels
aspect_ratios = [1.0, 1.5, 2.0]
levels = [2, 4, 8, 16]

results = []
all_pass = True

for a_ratio in aspect_ratios:
    b = 1.0  # normalize width to 1.0
    a = a_ratio * b
    K_ref = analytical_K(a, b, 1, 1)
    
    for L in levels:
        res = solve_plate_buckling(a, b, E, nu, thickness, L)
        entry = {
            "a_over_b": a_ratio,
            "truncation_order": L,
            "K_got": res.K_got,
            "K_ref": res.K_ref,
            "error_pct": res.error_pct,
            "Ncr_got": res.Ncr_got,
            "Ncr_ref": res.Ncr_ref,
            "pass": res.error_pct <= 3.0,
        }
        results.append(entry)
        if not entry["pass"]:
            all_pass = False

# Write results
with open(RESULTS_FILE, "w") as f:
    json.dump({
        "code": "BEM-PLATE-BUCKLING-SSSS",
        "params": {"E": E, "nu": nu, "thickness": thickness, "D": D},
        "results": results,
    }, f, indent=2)

# Write verdict
verdict = {
    "code": "BEM-PLATE-BUCKLING-SSSS",
    "verdict": "PASS" if all_pass else "FAIL",
    "summary": f"All {len(results)} cases pass |error| < 3% tolerance." if all_pass else f"{sum(1 for r in results if not r['pass'])} cases exceed 3% tolerance.",
    "details": {
        "aspect_ratios": aspect_ratios,
        "levels": levels,
        "tolerance_pct": 3.0,
        "total_cases": len(results),
        "passed": sum(1 for r in results if r["pass"]),
        "failed": sum(1 for r in results if not r["pass"]),
    },
}

with open(VERDICT_FILE, "w") as f:
    json.dump(verdict, f, indent=2)

print(json.dumps(verdict, indent=2))
