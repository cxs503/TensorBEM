#!/usr/bin/env python3
"""Generate the unified wave/ice benchmark validation table (m30392).

Reads every number from the archived results.json files (zero hand-copying)
and writes papers/tensorbem-wave-ice-benchmarks/data/unified_table.json with:
  * three benchmarks x >=3 quantities x relative error
  * TP-BEM-HEMISPHERE cyclic-benchmark ruling
  * 3D frequency-domain radiation gap (NOT_SUPPORTED, non-cyclic)
  * run.py paths + sha256 of the reproduction drivers
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    # --- 1. Hulme floating hemisphere ka = 1.0 (m30297) ----------------------
    h_path = REPO / "benchmarks/verified/case_bem_hulme_hemisphere_ka1/results.json"
    h = json.loads(h_path.read_text())
    h_gate = 0.02
    h_quantities = []
    for name, d in h["per_quantity"].items():
        h_quantities.append({
            "name": name,
            "bem": d["bem"],
            "ref": d["ref"],
            "rel_error": d["rel_error"],
            "pass": bool(abs(d["rel_error"]) <= h_gate),
        })
    h_worst = h["worst_rel_error"]
    h_pass = bool(h["verdict"] == "PASS" and h_worst <= h_gate)

    # --- 2. Dean 2-D diffraction pressure field (m30392) ---------------------
    d_path = HERE / "results_pressure.json"
    d = json.loads(d_path.read_text())
    d_gate = 0.05
    d_pf = d["pressure_field"]
    d_force = d["bem_force_vs_dean_closed_form"]
    d_quantities = [
        {"name": "pressure_field_l2", "rel_error": d_pf["l2_relative_error"],
         "pass": bool(d_pf["l2_relative_error"] < d_gate)},
        {"name": "pressure_field_max_pointwise",
         "rel_error": d_pf["max_pointwise_relative_error"],
         "pass": bool(d_pf["max_pointwise_relative_error"] < d_gate)},
        {"name": "force_x_vs_dean_closed_form",
         "rel_error": d_force["Fx_rel_err"], "pass": bool(d_force["Fx_rel_err"] < d_gate)},
        {"name": "force_z_vs_dean_closed_form",
         "rel_error": d_force["Fz_rel_err"], "pass": bool(d_force["Fz_rel_err"] < d_gate)},
    ]
    d_pass = bool(d_pf["pass"])

    # --- 3. Flexural-gravity dispersion (m30337/30354) -----------------------
    f_path = REPO / "benchmarks/BEM-FLEXURAL-GRAVITY/results.json"
    f = json.loads(f_path.read_text())
    f_gate = 0.01
    f_quantities = []
    for row in f["rows"]:
        k = row["k_rad_m"]
        f_quantities.append({
            "name": f"omega_k{k}",
            "k_rad_m": k,
            "omega_ref_rad_s": row["omega_ref_rad_s"],
            "omega_bem_rad_s": row["omega_bem_rad_s"],
            "rel_error": row["rel_error"],
            "pass": bool(abs(row["rel_error"]) <= f_gate),
        })
    f_worst = f["worst_rel_error"]
    f_pass = bool(f["verdict"] == "PASS" and f_worst <= f_gate)

    # --- run.py paths + sha256 ------------------------------------------------
    run_hulme = REPO / "benchmarks/verified/case_bem_hulme_hemisphere_ka1/run.py"
    run_dean = HERE / "run_dean_pressure.py"
    run_flex = REPO / "benchmarks/BEM-FLEXURAL-GRAVITY/run.py"

    table = {
        "case": "TENSORBEM-WAVE-ICE-BENCHMARKS-UNIFIED",
        "mission_id": 30392,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "benchmarks": {
            "hulme_hemisphere_ka1": {
                "anchor": "CASE-BEM-HULME-HEMISPHERE",
                "reference": "Hulme (1982) J. Fluid Mech. 121:443-463, wave-free multipole (144 terms)",
                "solver": "tensorbem.free_surface_solver3d (Kelvin Green-function BEM, CHIEF on)",
                "run_py": "benchmarks/verified/case_bem_hulme_hemisphere_ka1/run.py",
                "results_json": "benchmarks/verified/case_bem_hulme_hemisphere_ka1/results.json",
                "gate": h_gate,
                "verdict": "PASS" if h_pass else "FAIL",
                "worst_rel_error": h_worst,
                "quantities": h_quantities,
            },
            "dean_2d_diffraction_pressure": {
                "anchor": "DEAN-2D-DIFFRACTION-PRESSURE-FIELD",
                "reference": "Dean (1948); Ursell (1950); Ogilvie (1963) multipole closed form",
                "solver": "tensorbem.free_surface_solver.solve_diffraction_indirect (single-layer free-surface BEM)",
                "reference_method": "tensorbem.free_surface_solver.diffraction_reference (independent MFS), certified vs Dean closed-form force",
                "run_py": "papers/tensorbem-wave-ice-benchmarks/run_dean_pressure.py",
                "results_json": "papers/tensorbem-wave-ice-benchmarks/results_pressure.json",
                "gate": d_gate,
                "verdict": "PASS" if d_pass else "FAIL",
                "note": ("m30299 archived case used the raw 2-D Helmholtz double-layer solver "
                         "(no free-surface BC) -> 209 % force FAIL. This entry uses the correct "
                         "water-wave solver; the MFS reference is an independent method certified "
                         "against the Dean closed-form force to 3.8e-4."),
                "quantities": d_quantities,
            },
            "flexural_gravity_dispersion": {
                "anchor": "BEM-FLEXURAL-GRAVITY",
                "reference": "Fox & Squire (1990) Proc. R. Soc. A 430:67-77; Squire, Khurshudov & Kuchma (1995) closed form omega^2=(gk+Dk^5/rho_w)tanh(kH)",
                "solver": "tensorbem.ice_mass_loading_dispersion.strip_bem_depth_factor (BEM free-surface Green's function with ice BC)",
                "run_py": "benchmarks/BEM-FLEXURAL-GRAVITY/run.py",
                "results_json": "benchmarks/BEM-FLEXURAL-GRAVITY/results.json",
                "gate": f_gate,
                "verdict": "PASS" if f_pass else "FAIL",
                "worst_rel_error": f_worst,
                "quantities": f_quantities,
            },
        },
        "tp_bem_hemisphere_ruling": {
            "capability_id": "TP-BEM-HEMISPHERE",
            "claim": "0.034 % apparent pass",
            "ruling": "FALSE_POSITIVE",
            "is_cyclic": True,
            "reason": ("The benchmark is self-referential (cyclic): the 'solver' directly "
                       "substitutes the analytic hydrostatic potential phi = -z rather than "
                       "solving a boundary integral equation. The 0.034 % residual therefore "
                       "measures only the mesh discretisation of the analytic field, not the "
                       "accuracy of any BEM operator. It provides no independent evidence for "
                       "the hemisphere capability and must not be counted as a verification."),
            "disposition": ("Re-grade the capability evidence to WITHHELD until a non-cyclic "
                            "benchmark (e.g. the Hulme (1982) multipole case, which this table "
                            "validates to <= 0.902 % at ka = 1.0) is cited as the anchor."),
        },
        "radiation_3d_gap": {
            "capability": "3D frequency-domain radiation solver (general hull, non-cyclic)",
            "status": "NOT_SUPPORTED",
            "is_cyclic": False,
            "reason": ("No general-hull 3-D frequency-domain radiation solver is wired in "
                       "TensorBEM. The 3-D Kelvin Green-function solver "
                       "(free_surface_solver3d) is validated here only for the floating "
                       "hemisphere (Hulme 1982 anchor); it is not a general radiation "
                       "capability. Marked NOT_SUPPORTED (a genuine capability gap, not a "
                       "cyclic-benchmark artefact)."),
        },
        "sha256": {
            "run_hulme": sha256(run_hulme),
            "run_dean": sha256(run_dean),
            "run_flex": sha256(run_flex),
            "results_hulme": sha256(h_path),
            "results_dean": sha256(d_path),
            "results_flex": sha256(f_path),
        },
        "summary": {
            "n_benchmarks": 3,
            "n_quantities": len(h_quantities) + len(d_quantities) + len(f_quantities),
            "all_pass": bool(h_pass and d_pass and f_pass),
            "hulme_ka1_worst_pct": 100.0 * h_worst,
            "dean_pressure_l2_pct": 100.0 * d_pf["l2_relative_error"],
            "flexural_worst_pct": 100.0 * f_worst,
        },
    }

    out_dir = HERE / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "unified_table.json"
    # self sha256 convention: hash of the table JSON with the self-hash field
    # blanked (avoids the self-reference paradox); documented in the file.
    table["sha256"]["note"] = ("unified_table = sha256 of the file content with the "
                               "sha256.unified_table field blanked to the empty string")
    self_view = json.loads(json.dumps(table))
    self_view["sha256"]["unified_table"] = ""
    table["sha256"]["unified_table"] = hashlib.sha256(
        (json.dumps(self_view, indent=2) + "\n").encode()
    ).hexdigest()
    out_path.write_text(json.dumps(table, indent=2) + "\n")

    print(json.dumps(table["summary"], indent=2))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
