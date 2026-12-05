#!/usr/bin/env python3
"""One-click reproduction driver for CASE-BEM-HULME-HEMISPHERE-KA1 (m30297).

Decision (predeclared, fixed before any number below was produced)
-------------------------------------------------------------------
Does the 3-D deep-water Kelvin Green-function BEM in TensorBEM reproduce the
Hulme (1982) floating-hemisphere radiation coefficients (A11, A33) and damping
(B11, B33) plus the head-sea diffraction exciting forces (|Fx|, |Fz|) to better
than 2 % per quantity at ka = 1.0 on the documented 1024-panel mesh?

Reference (the quantity being trusted)
--------------------------------------
Hulme (1982), J. Fluid Mech. 121:443-463, wave-free multipole expansion in
spherical harmonics, evaluated by ``tensorbem.analytic.hulme_hemisphere_radiation``
at the 144-term truncation.  No digit of the printed table is transcribed
(publisher paywall, no copy in the sandbox); the reference is re-derived at run
time and its self-convergence is certified by four independent recomputations
(the quadrature ladder R1-R4) plus a 96->144 truncation check.

Four independent reference routes (all the 144-term truncation)
----------------------------------------------------------------
R1  144 terms, quad_order = 288   (canonical; the value injected into results.json)
R2  144 terms, quad_order = 576   (2x quadrature)
R3  144 terms, quad_order = 1152  (4x quadrature)
R4  144 terms, quad_order = 2304  (8x quadrature)
R1-R4 differ only in the projection quadrature order; their mutual agreement
certifies the quadrature error is negligible at the canonical setting.

Bonus checks (not gates of the four routes)
------------------------------------------
* truncation: the 96-term value must sit within 1e-3 of R1 (self-convergence).
* independent axis: the frozen capytaine (third-party BEM, 1600 panels) values
  must sit within 3 % of R1 (code-to-code corroboration).

Thresholds (predeclared)
------------------------
C1: |rel_error| <= 2 % for every one of the six quantities at ka = 1.0.
R-gates: R1 vs R2/R3/R4 max rel <= 1e-9.
T-gate: 96-term vs R1 max rel <= 1e-3.
I-gate: capytaine vs R1 max rel <= 3 %.
Stopping rule: the run is FAIL (and exits non-zero) if any gate fails; no
threshold is relaxed after inspecting results.

Reproduce
---------
    python3 benchmarks/verified/case_bem_hulme_hemisphere_ka1/run.py
Writes ``results.json`` (every number, zero hand-copy) and ``verdict.json``
(PASS/FAIL) next to this file; exits non-zero on FAIL.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorbem.analytic import hulme_hemisphere_radiation  # noqa: E402
from tensorbem.benchmarks.hulme_hemisphere_case import run_cell  # noqa: E402

DENSITY = 1025.0
GRAVITY = 9.80665
RADIUS = 1.0
AMPLITUDE = 1.0

QUANTITIES = (
    "A11_dimless",
    "B11_dimless",
    "A33_dimless",
    "B33_dimless",
    "Fx_dimless",
    "Fz_dimless",
)
PHASE_KEYS = ("phase_Fx_deg", "phase_Fz_deg")


def reference_route(ka: float, n_terms: int, quad_order: int) -> dict[str, float]:
    """One independent recomputation of the Hulme multipole reference."""
    r = hulme_hemisphere_radiation(
        ka,
        radius=RADIUS,
        amplitude=AMPLITUDE,
        density=DENSITY,
        gravity=GRAVITY,
        n_terms=n_terms,
        quad_order=quad_order,
    )
    scale_f = DENSITY * GRAVITY * AMPLITUDE * RADIUS * RADIUS
    fx = complex(r.excitation_force_x) / scale_f
    fz = complex(r.excitation_force_z) / scale_f
    return {
        "A11_dimless": float(r.surge_added_mass_dimless),
        "B11_dimless": float(r.surge_damping_dimless),
        "A33_dimless": float(r.heave_added_mass_dimless),
        "B33_dimless": float(r.heave_damping_dimless),
        "Fx_dimless": float(abs(fx)),
        "Fz_dimless": float(abs(fz)),
        "phase_Fx_deg": float(math.degrees(math.atan2(fx.imag, fx.real))),
        "phase_Fz_deg": float(math.degrees(math.atan2(fz.imag, fz.real))),
    }


def max_rel(a: dict, b: dict, keys=QUANTITIES) -> float:
    return max(abs(a[k] - b[k]) / abs(a[k]) for k in keys)


def main() -> int:
    case = json.loads((HERE / "case.json").read_text())
    ka = float(case["frequency"]["ka"])
    subdivisions = int(case["mesh"]["subdivisions"])

    # --- reference: four independent routes (all 144-term truncation) -------
    t0 = time.time()
    routes = {
        "R1_canonical": reference_route(ka, 144, 288),
        "R2_finer_quadrature": reference_route(ka, 144, 576),
        "R3_finer_quadrature_2": reference_route(ka, 144, 1152),
        "R4_finer_quadrature_3": reference_route(ka, 144, 2304),
    }
    ref = routes["R1_canonical"]
    ref_wall = time.time() - t0

    rg = case["route_gates"]
    route_checks = {
        "R1_vs_R2": {"max_rel": max_rel(ref, routes["R2_finer_quadrature"]), "gate": rg["R1_vs_R2_max_rel"]},
        "R1_vs_R3": {"max_rel": max_rel(ref, routes["R3_finer_quadrature_2"]), "gate": rg["R1_vs_R3_max_rel"]},
        "R1_vs_R4": {"max_rel": max_rel(ref, routes["R4_finer_quadrature_3"]), "gate": rg["R1_vs_R4_max_rel"]},
    }
    routes_pass = all(c["max_rel"] <= c["gate"] for c in route_checks.values())

    # --- bonus: 96 -> 144 truncation self-convergence -----------------------
    tc = case["truncation_check"]
    trunc = reference_route(ka, tc["n_terms"], tc["quad_order"])
    trunc_check = {
        "n_terms": tc["n_terms"],
        "quad_order": tc["quad_order"],
        "values": trunc,
        "max_rel_vs_R1": max_rel(ref, trunc),
        "gate": tc["max_rel_vs_R1"],
    }
    trunc_pass = trunc_check["max_rel_vs_R1"] <= trunc_check["gate"]

    # --- BEM solve at ka, 1024 panels ---------------------------------------
    t0 = time.time()
    cell = run_cell(ka, subdivisions)
    bem_wall = time.time() - t0

    # --- per-quantity error (BEM vs R1 reference) ---------------------------
    gate = float(case["gate"]["C1_per_quantity_rel_error"])
    per_qty: dict[str, dict] = {}
    for k in QUANTITIES:
        bem = float(cell[k])
        r = float(ref[k])
        per_qty[k] = {"bem": bem, "ref": r, "rel_error": (bem - r) / abs(r)}
    worst = max(per_qty, key=lambda k: abs(per_qty[k]["rel_error"]))
    worst_err = abs(per_qty[worst]["rel_error"])
    c1_pass = worst_err <= gate

    # --- bonus: independent axis (frozen capytaine) -------------------------
    cap_check = None
    cap_path = REPO / "benchmarks" / "verified" / "casepool_bem_hulme_hemisphere" / "capytaine_excitation.json"
    if cap_path.is_file():
        capd = json.loads(cap_path.read_text())
        ref_level = max(capd["levels"], key=lambda L: int(L["n_faces"]))
        vkeys = ref_level["values"]
        ka_key = next(k for k in vkeys if abs(float(k) - ka) < 1e-12)
        cap_vals = vkeys[ka_key]
        cap_map = {
            "A11_dimless": float(cap_vals["A11"]),
            "B11_dimless": float(cap_vals["B11"]),
            "A33_dimless": float(cap_vals["A33"]),
            "B33_dimless": float(cap_vals["B33"]),
            "Fx_dimless": float(cap_vals["Fx_dimless"]),
            "Fz_dimless": float(cap_vals["Fz_dimless"]),
        }
        cap_check = {
            "n_faces": int(ref_level["n_faces"]),
            "values": cap_map,
            "max_rel_vs_R1": max_rel(ref, cap_map),
            "gate": float(case["independent_axis"]["max_rel_vs_R1"]),
        }
    cap_pass = cap_check is None or cap_check["max_rel_vs_R1"] <= cap_check["gate"]

    # --- verdict -------------------------------------------------------------
    verdict_pass = bool(c1_pass and routes_pass and trunc_pass and cap_pass)

    results = {
        "case": case["case"],
        "mission_id": case["mission_id"],
        "anchor": case["anchor"],
        "ka": ka,
        "mesh": {"panels": int(cell["panels"]), "subdivisions": subdivisions},
        "solver": case["solver"],
        "reference": case["reference"],
        "normalisation": case["normalisation"],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "reference_routes": {
            "note": case["reference_routes"]["note"],
            "routes": routes,
            "agreement": route_checks,
            "pass": routes_pass,
            "wall_seconds": ref_wall,
        },
        "truncation_check": {**trunc_check, "pass": trunc_pass},
        "bem": {
            "wall_seconds": bem_wall,
            "condition_number": float(cell["condition_number"]),
            "mesh_volume": float(cell["mesh_volume"]),
            "mesh_waterplane_area": float(cell["mesh_waterplane_area"]),
            "radiation_relative_residual": float(cell["radiation_relative_residual"]),
            "diffraction_relative_residual": float(cell.get("diffraction_relative_residual", float("nan"))),
            "values": {k: float(cell[k]) for k in QUANTITIES + PHASE_KEYS},
        },
        "per_quantity": per_qty,
        "independent_axis": cap_check,
        "gate": case["gate"],
        "worst_quantity": worst,
        "worst_rel_error": worst_err,
        "c1_pass": c1_pass,
        "verdict": "PASS" if verdict_pass else "FAIL",
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    verdict = {
        "case": case["case"],
        "mission_id": case["mission_id"],
        "verdict": "PASS" if verdict_pass else "FAIL",
        "c1_per_quantity": {
            "pass": c1_pass,
            "gate": gate,
            "worst_quantity": worst,
            "worst_rel_error": worst_err,
            "per_quantity": {k: per_qty[k]["rel_error"] for k in QUANTITIES},
        },
        "reference_routes": {"pass": routes_pass, "checks": route_checks},
        "truncation_check": {"pass": trunc_pass, "max_rel_vs_R1": trunc_check["max_rel_vs_R1"]},
        "independent_axis": (
            {"pass": cap_pass, "max_rel_vs_R1": cap_check["max_rel_vs_R1"], "n_faces": cap_check["n_faces"]}
            if cap_check
            else None
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")

    print(json.dumps(verdict, indent=2))
    return 0 if verdict_pass else 1


if __name__ == "__main__":
    sys.exit(main())
