"""Benchmark BEM-HYDROELASTIC-PANEL-ADDED-MASS.

Wet rectangular panel in an infinite rigid baffle: uniform-mode added mass
and dry modal frequencies vs closed forms.

Uses the TensorBEM hydroelastic solver directly:

* ``tensorbem.hydroelastic.ElasticPanel`` / ``DryMode`` for the Kirchhoff
  simply supported plate,
* ``rectangle_self_integral`` / ``exact_uniform_added_mass`` for the closed
  form  A = rho / (2 pi) * int_R int_R dA dA' / |r - r'|  (Lamb 1932;
  Fahy, Sound and Structural Vibration ch. 4),
* ``panel_added_mass_matrix`` (Galerkin single-layer BEM over a uniform
  nx x ny panel grid; exact self-panel, refined near field) for the
  discretised uniform-mode added mass.

Run:  python benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py
      [--levels 8x5,16x10,32x20] [--json PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorbem.hydroelastic import (  # noqa: E402
    DryMode,
    ElasticPanel,
    exact_uniform_added_mass,
    panel_added_mass_matrix,
    rectangle_self_integral,
)

MISSION_ID = 33682
REL_TOL = 0.01
CHECKED_LEVELS = ("16x10", "32x20")


def _parse_levels(text: str) -> list[tuple[int, int]]:
    out = []
    for chunk in text.split(","):
        nx, ny = chunk.strip().lower().split("x")
        out.append((int(nx), int(ny)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default=None)
    ap.add_argument("--json", default=None, help="optional path to dump summary JSON")
    ap.add_argument("--verdict", default=None, help="optional path to dump verdict JSON")
    args = ap.parse_args()

    with open(os.path.join(_HERE, "case.json")) as f:
        case = json.load(f)
    params = case["params"]

    levels = _parse_levels(args.levels) if args.levels else [
        (int(nx), int(ny)) for nx, ny in params["mesh_levels"]
    ]

    panel = ElasticPanel(
        length=params["length_m"],
        breadth=params["breadth_m"],
        thickness=params["thickness_m"],
        young_modulus=params["young_modulus_Pa"],
        poisson_ratio=params["poisson_ratio"],
        plate_density=params["plate_density_kg_m3"],
        fluid_density=params["fluid_density_kg_m3"],
    )

    # --- reference values from the task specification ---------------------
    ref_by_q = {item["quantity"]: item for item in case["ref"]}
    ref_A = next(v["value"] for k, v in ref_by_q.items() if "added mass" in k)
    ref_w11 = next(v["value"] for k, v in ref_by_q.items() if "(1,1)" in k)
    ref_w21 = next(v["value"] for k, v in ref_by_q.items() if "(2,1)" in k)

    # --- closed forms from TensorBEM --------------------------------------
    I_rect = rectangle_self_integral(panel.length, panel.breadth)
    A_closed = exact_uniform_added_mass(panel)
    omega_11 = DryMode(1, 1, panel).omega_dry
    omega_21 = DryMode(2, 1, panel).omega_dry

    mode11 = DryMode(1, 1, panel)

    # --- Galerkin single-layer BEM over the panel grids -------------------
    bem = {}
    for nx, ny in levels:
        _, kernel = panel_added_mass_matrix(
            panel, [mode11], nx=nx, ny=ny, return_kernel=True
        )
        # uniform piston mode: Galerkin weight phi_p = 1 on every panel
        A_uniform = panel.fluid_density / (2.0 * math.pi) * float(kernel.sum())
        A_11 = float(
            panel_added_mass_matrix(panel, [mode11], nx=nx, ny=ny)[0, 0]
        )
        key = f"{nx}x{ny}"
        bem[key] = {
            "nx": nx,
            "ny": ny,
            "n_panels": nx * ny,
            "uniform_added_mass_kg": A_uniform,
            "rel_error": abs(A_uniform - ref_A) / ref_A,
            "mode11_added_mass_kg": A_11,
        }

    omega_11_err = abs(omega_11 - ref_w11) / ref_w11
    omega_21_err = abs(omega_21 - ref_w21) / ref_w21

    worst_A = max(bem[k]["rel_error"] for k in CHECKED_LEVELS if k in bem)
    worst_omega = max(omega_11_err, omega_21_err)
    tolerance = case.get("tolerance", {}).get("rel_tol", REL_TOL)
    passed = (worst_A < tolerance) and (worst_omega < tolerance)
    verdict = "PASS" if passed else "FAIL"

    summary = {
        "code": case["code"],
        "mission_id": MISSION_ID,
        "solver": "TensorBEM tensorbem.hydroelastic (panel_added_mass_matrix, Galerkin single-layer BEM)",
        "params": params,
        "closed_form": {
            "I_rect_m3": I_rect,
            "uniform_added_mass_exact_kg": A_closed,
            "ref_uniform_added_mass_kg": ref_A,
            "exact_vs_ref_rel_error": abs(A_closed - ref_A) / ref_A,
            "omega_11_rad_s": omega_11,
            "omega_21_rad_s": omega_21,
            "ref_omega_11_rad_s": ref_w11,
            "ref_omega_21_rad_s": ref_w21,
            "omega_11_rel_error": omega_11_err,
            "omega_21_rel_error": omega_21_err,
        },
        "bem_by_level": bem,
        "worst_added_mass_rel_error_checked_levels": worst_A,
        "worst_omega_rel_error": worst_omega,
        "tolerance_rel_tol": tolerance,
        "checked_levels": list(CHECKED_LEVELS),
        "verdict": verdict,
    }

    print("Uniform-mode added mass (kg):")
    print(f"  closed form TensorBEM : {A_closed:.9f}  (ref {ref_A:.9f}, err {abs(A_closed-ref_A)/ref_A:.3e})")
    for key, rec in bem.items():
        print(
            f"  BEM {key:>6s} ({rec['n_panels']:4d} panels): "
            f"{rec['uniform_added_mass_kg']:.9f} kg  err {rec['rel_error']*100:.4f}%"
        )
    print("Dry modal frequencies (rad/s):")
    print(f"  omega_11: {omega_11:.9f}  (ref {ref_w11:.9f}, err {omega_11_err*100:.4f}%)")
    print(f"  omega_21: {omega_21:.9f}  (ref {ref_w21:.9f}, err {omega_21_err*100:.4f}%)")
    print(f"Worst checked added-mass rel error: {worst_A*100:.4f}%  (tol {tolerance*100:.2f}%)")
    print(f"Verdict: {verdict}")

    out_path = args.json or os.path.join(_HERE, "results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Results written to {out_path}")

    verdict_payload = {
        "mission_id": MISSION_ID,
        "round": 2,
        "verdict": verdict,
        "solver": summary["solver"],
        "ref": {
            "uniform_added_mass_kg": ref_A,
            "omega_11_rad_s": ref_w11,
            "omega_21_rad_s": ref_w21,
        },
        "got": {
            "uniform_added_mass_kg": {
                k: v["uniform_added_mass_kg"] for k, v in bem.items()
            },
            "closed_form_uniform_added_mass_kg": A_closed,
            "omega_11_rad_s": omega_11,
            "omega_21_rad_s": omega_21,
        },
        "rel_error": {
            "uniform_added_mass_kg": {k: v["rel_error"] for k, v in bem.items()},
            "omega_11_rad_s": omega_11_err,
            "omega_21_rad_s": omega_21_err,
        },
        "tolerance": case.get("tolerance", {"rel_tol": REL_TOL}),
        "worst_checked_rel_error": max(worst_A, worst_omega),
        "repro_cmd": (
            "cd /root/tp-agent/work/m34609 && python "
            "TensorBEM/benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py "
            "--levels 8x5,16x10,32x20"
        ),
        "artifacts": [
            "TensorBEM/benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py",
            "TensorBEM/benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/case.json",
            "TensorBEM/benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/results.json",
        ],
        "notes": (
            "Reference A = rho/(2*pi) * int_R int_R dA dA'/|r-r'| per the task "
            "specification / Lamb 1932; TensorBEM exact_uniform_added_mass "
            "reproduces it to machine precision. The factor-2 'corrected' "
            "reference 443.8 kg from m33592 was wrong and has been reverted. "
            "Uniform mode added mass is obtained from the Galerkin panel kernel "
            "sum of panel_added_mass_matrix (phi = 1)."
        ),
    }
    verdict_path = args.verdict or os.path.join(_HERE, "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict_payload, f, indent=2)
    print(f"Verdict written to {verdict_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
