#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-RAD-DIFF.

Floating hemisphere (a = 1 m, flat face flush with the free surface, deep water,
rho = 1025 kg/m3, g = 9.80665 m/s2) in frequency-domain radiation (surge, heave)
and head-on diffraction.  Checks added mass A11/A33, radiation damping B11/B33
and excitation forces X1/X3 against the Hulme (1982) wave-free spherical
multipole reference implemented in-repo as
``tensorbem.analytic.hulme_hemisphere_radiation`` (n_terms=48, quad_order=128).

Reference verification (4-way): the multipole reference is recomputed with four
independent truncation/quadrature configurations; their mutual spread is the
reference's own truncation uncertainty and is recorded in results.json.

Decision rule (predeclared in case.json): PASS iff the max relative error of
A11, A33, B11, B33 (BEM vs Hulme) across ka in [0.1, 0.5, 1.0, 2.0] is <= 5%,
and every anchor reference value listed in case.json (including |X3| at ka=1.0)
is met at the same 5% level.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Add TensorBEM source to path (repo-root src/ holds the real 3-D solver)
REPO_ROOT = Path(__file__).resolve().parents[3]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_diffraction_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation

# --- Constants (from case spec) ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
WAVE_ANGLE = 0.0  # head-on
SUBDIVISIONS = 4  # 4 * 4**4 = 1024 panels
EXACT_NABLA = 2.0 * math.pi * RADIUS**3 / 3.0  # 2.0943951023931953 m^3
REF_TERMS = 48
REF_QUAD_ORDER = 128
REF_CONFIGS = [
    {"n_terms": 48, "quad_order": 128},
    {"n_terms": 64, "quad_order": 128},
    {"n_terms": 48, "quad_order": 256},
    {"n_terms": 64, "quad_order": 256},
]
REL_TOL = 0.05  # 5% tolerance (case.json)

QUANTITIES = ("A11", "A33", "B11", "B33", "X1", "X3")


def compute_reference(ka: float, n_terms: int, quad_order: int) -> dict:
    """One multipole configuration of the Hulme reference, dimensionless."""
    ref = hulme_hemisphere_radiation(
        ka, radius=RADIUS, amplitude=WAVE_AMP,
        density=DENSITY, gravity=GRAVITY,
        n_terms=n_terms, quad_order=quad_order,
    )
    omega = ref.omega
    return {
        "A11": ref.surge_added_mass_dimless,
        "A33": ref.heave_added_mass_dimless,
        "B11": ref.surge_damping_dimless,
        "B33": ref.heave_damping_dimless,
        "X1": abs(ref.excitation_force_x) / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2),
        "X3": abs(ref.excitation_force_z) / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2),
        "omega": omega,
    }


def run_case(out_dir: Path, ka_values: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)
    # Anchor references from the case spec, keyed by (ka, quantity).
    # Quantity name is parsed from the locator suffix (e.g.
    # "...hulme_hemisphere_radiation(ka=0.1, ...).surge_added_mass_dimless").
    LOCATOR_TO_QTY = {
        "surge_added_mass_dimless": "A11",
        "heave_added_mass_dimless": "A33",
        "surge_damping_dimless": "B11",
        "heave_damping_dimless": "B33",
        "excitation_force_x": "X1",
        "excitation_force_z": "X3",
    }
    anchor_ref = {}
    for r in case["ref"]:
        ka = float(r["locator"].split("ka=")[1].split(",")[0])
        suffix = r["locator"].rsplit(".", 1)[1]
        if suffix not in LOCATOR_TO_QTY:
            raise ValueError(f"unrecognized reference locator suffix: {suffix}")
        anchor_ref[(ka, LOCATOR_TO_QTY[suffix])] = r["value"]

    mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
    n_panels = len(mesh.faces)
    print(f"Mesh: {n_panels} panels, subdivisions={SUBDIVISIONS}")

    results = []
    t_start = time.time()

    for ka in ka_values:
        nu = ka / RADIUS  # deep water: omega^2 = g k, so nu = k = ka/a
        t0 = time.time()
        print(f"Running ka={ka:.2f} (nu={nu:.4f})...")

        ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")

        # --- Radiation: surge (mode 0) and heave (mode 2) ---
        rad = solve_radiation_3d(
            mesh=mesh, nu=nu, modes=[0, 2],
            density=DENSITY, gravity=GRAVITY, operators=ops,
        )
        omega = rad.omega
        A11 = rad.added_mass[0, 0] / (DENSITY * EXACT_NABLA)
        A33 = rad.added_mass[1, 1] / (DENSITY * EXACT_NABLA)
        B11 = rad.damping[0, 0] / (DENSITY * EXACT_NABLA * omega)
        B33 = rad.damping[1, 1] / (DENSITY * EXACT_NABLA * omega)

        # --- Head-on diffraction: excitation forces X1 (surge), X3 (heave) ---
        diff = solve_diffraction_3d(
            mesh=mesh, nu=nu, amplitude=WAVE_AMP, wave_angle=WAVE_ANGLE,
            density=DENSITY, gravity=GRAVITY, operators=ops,
        )
        X1 = abs(diff.excitation_force[0]) / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)
        X3 = abs(diff.excitation_force[2]) / (DENSITY * GRAVITY * WAVE_AMP * RADIUS**2)

        got = {"A11": A11, "A33": A33, "B11": B11, "B33": B33, "X1": X1, "X3": X3}

        # --- Reference: in-repo multipole at the case locator config ---
        ref = compute_reference(ka, REF_TERMS, REF_QUAD_ORDER)

        # --- 4-way reference verification ---
        cfg_results = [
            compute_reference(ka, c["n_terms"], c["quad_order"]) for c in REF_CONFIGS
        ]
        spread = {}
        for q in QUANTITIES:
            vals = np.array([c[q] for c in cfg_results])
            spread[q] = float(np.max(np.abs(vals - vals.mean())))

        rel_error = {}
        for q in QUANTITIES:
            rv = ref[q]
            rel_error[q] = abs(got[q] - rv) / abs(rv) if rv != 0 else 0.0

        print(f"  A11: {A11:.6f} (ref {ref['A11']:.6f}, err {rel_error['A11']:.4%})")
        print(f"  A33: {A33:.6f} (ref {ref['A33']:.6f}, err {rel_error['A33']:.4%})")
        print(f"  B11: {B11:.6f} (ref {ref['B11']:.6f}, err {rel_error['B11']:.4%})")
        print(f"  B33: {B33:.6f} (ref {ref['B33']:.6f}, err {rel_error['B33']:.4%})")
        print(f"  X1 : {X1:.6f} (ref {ref['X1']:.6f}, err {rel_error['X1']:.4%})")
        print(f"  X3 : {X3:.6f} (ref {ref['X3']:.6f}, err {rel_error['X3']:.4%})")
        print(f"  4-way ref spread (max |v-mean|): "
              + ", ".join(f"{q}={spread[q]:.2e}" for q in QUANTITIES))
        print(f"  solve: cond={ops.condition_number:.3e} "
              f"rad_res={rad.relative_residual:.2e} diff_res={diff.relative_residual:.2e} "
              f"({time.time() - t0:.1f} s)")

        results.append({
            "ka": float(ka),
            "nu": float(nu),
            "omega": float(omega),
            "got": {q: float(got[q]) for q in QUANTITIES},
            "ref": {q: float(ref[q]) for q in QUANTITIES},
            "rel_error": {q: float(rel_error[q]) for q in QUANTITIES},
            "ref_4way_spread": spread,
            "diagnostics": {
                "condition_number": float(ops.condition_number),
                "radiation_relative_residual": float(rad.relative_residual),
                "diffraction_relative_residual": float(diff.relative_residual),
                "radiation_solve_method": rad.solve_method,
                "diffraction_solve_method": diff.solve_method,
                "wall_time_s": float(time.time() - t0),
            },
        })

    # --- Decision ---
    rad_quantities = ("A11", "A33", "B11", "B33")
    worst_rad = max(r["rel_error"][q] for r in results for q in rad_quantities)
    worst_ka_rad = max(
        ((r["ka"], q, r["rel_error"][q]) for r in results for q in rad_quantities),
        key=lambda t: t[2],
    )
    # Anchor references from case.json (7 values incl. |X3| at ka=1.0)
    anchor_errors = {}
    for (ka, q), rv in anchor_ref.items():
        row = next((r for r in results if abs(r["ka"] - ka) < 1e-12), None)
        if row is None:
            continue  # anchor ka not part of this run's ka set
        anchor_errors[f"{q}@ka={ka}"] = abs(row["got"][q] - rv) / abs(rv)
    worst_anchor = max(anchor_errors.values()) if anchor_errors else float("nan")
    worst_ka_anchor = max(anchor_errors, key=anchor_errors.get) if anchor_errors else "n/a"

    anchor_ok = (worst_anchor <= REL_TOL) if anchor_errors else True
    all_pass = (worst_rad <= REL_TOL) and anchor_ok
    verdict = "PASS" if all_pass else "FAIL"

    results_out = {
        "case": case["code"],
        "mesh": {"panels": n_panels, "subdivisions": SUBDIVISIONS,
                 "nabla_m3": EXACT_NABLA},
        "reference": {
            "source": "Hulme (1982) J. Fluid Mech. 121:443-463; in-repo "
                      "tensorbem.analytic.hulme_hemisphere_radiation",
            "locator_config": {"n_terms": REF_TERMS, "quad_order": REF_QUAD_ORDER},
            "4way_configs": REF_CONFIGS,
        },
        "rows": results,
        "total_wall_time_s": float(time.time() - t_start),
    }
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"Results written to {results_path}")

    verdict_out = {
        "mission_id": 35665,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "source": "Hulme (1982) J. Fluid Mech. 121:443-463; in-repo "
                      "tensorbem.analytic.hulme_hemisphere_radiation "
                      "(n_terms=48, quad_order=128)",
            "anchors": {f"{q}@ka={ka}": v for (ka, q), v in anchor_ref.items()},
            "full_grid": {
                f"ka={r['ka']}": {q: r["ref"][q] for q in QUANTITIES}
                for r in results
            },
        },
        "got": {
            f"ka={r['ka']}": {q: r["got"][q] for q in QUANTITIES} for r in results
        },
        "rel_error": {
            f"ka={r['ka']}": {q: r["rel_error"][q] for q in QUANTITIES}
            for r in results
        },
        "anchor_rel_error": anchor_errors,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of A11, A33, B11, B33 (BEM vs Hulme) "
                        "across ka in [0.1, 0.5, 1.0, 2.0]; anchor refs (incl. "
                        "|X3| at ka=1.0) checked at the same level",
        },
        "worst": {
            "radiation_max_rel_error": float(worst_rad),
            "radiation_worst_at": {"ka": worst_ka_rad[0], "quantity": worst_ka_rad[1]},
            "anchor_max_rel_error": float(worst_anchor),
            "anchor_worst_at": worst_ka_anchor,
        },
        "repro_cmd": "PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD-DIFF/run.py --ka 0.1 0.5 1.0 2.0",
        "artifacts": [
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD-DIFF/results.json",
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD-DIFF/case.json",
        ],
        "notes": (
            f"Mesh: {n_panels} panels (subdivisions={SUBDIVISIONS}). "
            f"Worst radiation error {worst_ka_rad[1]} at ka={worst_ka_rad[0]}: "
            f"{worst_rad:.4%} vs {REL_TOL:.0%} tolerance. "
            f"Worst anchor error {worst_ka_anchor}: {worst_anchor:.4%}. "
            f"Reference 4-way spread (max |v-mean|) <= "
            f"{max(max(r['ref_4way_spread'].values()) for r in results):.2e} "
            f"(reference truncation uncertainty, << 5% tolerance). "
            f"Time convention exp(-i*omega*t), unit velocity amplitude, "
            f"head-on waves amplitude 1.0. Verdict: {verdict}."
        ),
    }
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_out, f, indent=2)
    print(f"Verdict written to {verdict_path}")
    anchor_str = f"{worst_anchor:.4%}" if anchor_errors else "n/a"
    print(f"VERDICT: {verdict} (worst radiation err {worst_rad:.4%}, "
          f"worst anchor err {anchor_str}, tol {REL_TOL:.0%})")

    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).parent))
    parser.add_argument("--ka", nargs="+", type=float, default=[0.1, 0.5, 1.0, 2.0])
    parser.add_argument("--panels", type=int, default=1024,
                        help="informational; mesh is fixed at 1024 panels (subdivisions=4)")
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out), args.ka))
