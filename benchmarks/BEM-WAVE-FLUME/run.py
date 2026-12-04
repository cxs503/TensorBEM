#!/usr/bin/env python3
"""Run BEM-WAVE-FLUME benchmark case (one-click reproduce).

Reproduces the piston-wavemaker transfer-function verification at kh=0.5 with
8 panels: the BEM H/S (Kochin far-field route) is compared against the
Biesel-Havelock closed form.  The script is self-contained -- it resolves the
repo's ``src`` from its own location, so it runs from any checkout.
"""

import json
import sys
from pathlib import Path

# Resolve the TensorBEM source tree from this script's location:
#   benchmarks/BEM-WAVE-FLUME/run.py -> repo root -> src/
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorbem.wavemaker import solve_wavemaker, transfer_function


def main() -> None:
    # Parameters from case.json
    case = {
        "code": "BEM-WAVE-FLUME",
        "kh": 0.5,
        "kind": "piston",
        "depth_m": 1.0,
        "panels": 8,
        "g_m_s2": 9.80665,
        "rho_kg_m3": 1025.0,
    }
    kh = case["kh"]
    kind = case["kind"]
    depth = case["depth_m"]
    panels = case["panels"]
    stroke = 1.0
    gravity = case["g_m_s2"]

    # Run the solver (Kochin far-field route + free-surface probe route)
    result = solve_wavemaker(
        kind=kind,
        kh=kh,
        depth=depth,
        panels=panels,
        stroke=stroke,
        gravity=gravity,
    )

    # Biesel-Havelock closed-form reference (independent of the BEM solve)
    ref_value = transfer_function(kind, kh)

    # Relative error of the BEM transfer vs the closed form
    rel_error = abs(result.transfer_bem - ref_value) / ref_value

    output = {
        "case": case["code"],
        "params": {
            "kh": kh,
            "kind": kind,
            "depth": depth,
            "panels": panels,
            "stroke": stroke,
            "gravity": gravity,
        },
        "results": {
            "transfer_bem": result.transfer_bem,
            "transfer_analytic": result.transfer_analytic,
            "relative_error": result.relative_error,
            "kochin_amplitude": str(result.kochan_amplitude),
            "probe_amplitude": str(result.probe_amplitude),
            "route_disagreement": result.route_disagreement,
            "condition_number": result.condition_number,
            "relative_residual": result.relative_residual,
        },
        "reference": {
            "value": ref_value,
            "source": "Biesel-Havelock closed form",
        },
        "verdict": {
            "passed": rel_error <= 0.01,
            "rel_error": rel_error,
            "tolerance": 0.01,
        },
    }

    # Write results next to the script (same directory as case.json/verdict.json)
    output_path = Path(__file__).resolve().parent / "results.json"
    output_path.write_text(json.dumps(output, indent=2))

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
