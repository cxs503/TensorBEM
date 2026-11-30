#!/usr/bin/env python3
"""CASE-BEM-HULME-HEMISPHERE comparison-artifact generator (m28614).

Runs the floating-hemisphere (Hulme 1982, JFM 121:443-463) radiation +
diffraction verification on the case mesh (1024 constant panels,
subdivisions = 4) and emits ``benchmarks/hulme_hemisphere/comparison.json``
with per-case error judgments for added mass, radiation damping and RAO
against the semi-analytical wave-free multipole reference.

The RAO is the *motion* response amplitude operator (per unit incident-wave
amplitude), derived from the frequency-domain equation of motion
``[-w^2(M+A) - i w B + C] xi = F_exc`` with the exact displaced volume
``nabla = 2*pi*a^3/3`` and waterplane ``A_wp = pi*a^2``:

    heave |z/A| = Fz_dimless / (pi * |1 - (2/3) ka (1 + A33_dimless)
                                 + i (2/3) ka B33_dimless|)
    surge |x/A| = Fx_dimless / ((2/3) ka * pi * |(1 + A11_dimless)
                                 + i B11_dimless|)

so the RAO comparison is a *derived* comparison: both the BEM and the
reference RAO are evaluated by the same closed-form expression from the
respective (A, B, F) tables, and the relative error is reported per case.

Predeclared gate (task R69): |relative error| < 15 % for every quantity
(added mass, damping, RAO) at every ka in the band; >= 3 cases reported;
all numbers read from the emitted JSON (zero hand-copying).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from tensorbem.benchmarks import hulme_hemisphere_case as case

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
AMPLITUDE = 1.0
BAND_KA = (0.2, 0.5, 0.8, 1.0, 1.5, 2.0)
CASE_SUBDIVISIONS = 4          # 4 * 4**4 = 1024 constant panels
GATE = 0.15                    # task gate: < 15 %
QUANTITIES = (
    "A11_dimless", "A33_dimless",
    "B11_dimless", "B33_dimless",
    "Fx_dimless", "Fz_dimless",
)


def heave_rao(ka: float, fz: float, a33: float, b33: float) -> float:
    """Heave motion RAO |z/A| from the dimensionless (Fz, A33, B33) table."""
    denom = abs(complex(1.0 - (2.0 / 3.0) * ka * (1.0 + a33),
                        (2.0 / 3.0) * ka * b33))
    return fz / (math.pi * denom)


def surge_rao(ka: float, fx: float, a11: float, b11: float) -> float:
    """Surge motion RAO |x/A| from the dimensionless (Fx, A11, B11) table."""
    denom = abs(complex(1.0 + a11, b11))
    return fx / ((2.0 / 3.0) * ka * math.pi * denom)


def build_case(ka: float) -> dict:
    """One (ka, case-mesh) cell: BEM solve + reference + RAO + errors."""
    cell = case.run_cell(ka, CASE_SUBDIVISIONS)
    ref = cell["reference"]

    rao = {
        "heave": {
            "bem": heave_rao(ka, cell["Fz_dimless"], cell["A33_dimless"],
                              cell["B33_dimless"]),
            "ref": heave_rao(ka, ref["Fz_dimless"], ref["A33_dimless"],
                             ref["B33_dimless"]),
        },
        "surge": {
            "bem": surge_rao(ka, cell["Fx_dimless"], cell["A11_dimless"],
                              cell["B11_dimless"]),
            "ref": surge_rao(ka, ref["Fx_dimless"], ref["A11_dimless"],
                             ref["B11_dimless"]),
        },
    }
    for mode in ("heave", "surge"):
        rao[mode]["rel_err"] = (
            rao[mode]["bem"] - rao[mode]["ref"]
        ) / abs(rao[mode]["ref"])

    entry = {
        "ka": ka,
        "panels": cell["panels"],
        "subdivisions": cell["subdivisions"],
        "condition_number": cell["condition_number"],
        "mesh_volume": cell["mesh_volume"],
        "mesh_waterplane_area": cell["mesh_waterplane_area"],
        "wall_seconds": cell["wall_seconds"],
        "added_mass": {
            "A11": {"bem": cell["A11_dimless"], "ref": ref["A11_dimless"],
                    "rel_err": cell["rel_error_A11_dimless"]},
            "A33": {"bem": cell["A33_dimless"], "ref": ref["A33_dimless"],
                    "rel_err": cell["rel_error_A33_dimless"]},
        },
        "damping": {
            "B11": {"bem": cell["B11_dimless"], "ref": ref["B11_dimless"],
                    "rel_err": cell["rel_error_B11_dimless"]},
            "B33": {"bem": cell["B33_dimless"], "ref": ref["B33_dimless"],
                    "rel_err": cell["rel_error_B33_dimless"]},
        },
        "excitation": {
            "Fx": {"bem": cell["Fx_dimless"], "ref": ref["Fx_dimless"],
                   "rel_err": cell["rel_error_Fx_dimless"]},
            "Fz": {"bem": cell["Fz_dimless"], "ref": ref["Fz_dimless"],
                   "rel_err": cell["rel_error_Fz_dimless"]},
        },
        "rao": rao,
    }
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="benchmarks/hulme_hemisphere")
    parser.add_argument("--ka", type=float, nargs="*", default=list(BAND_KA),
                        help="ka values to run (default: full band)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kas = args.ka or list(BAND_KA)
    entries = [build_case(ka) for ka in kas]

    # --- verdict: worst |rel err| over all quantities and all cases ---------
    all_errs = []
    for e in entries:
        for q in ("added_mass", "damping", "excitation"):
            for k, v in e[q].items():
                all_errs.append((abs(v["rel_err"]), q, k, e["ka"]))
        for mode in ("heave", "surge"):
            all_errs.append((abs(e["rao"][mode]["rel_err"]), "rao", mode,
                             e["ka"]))
    worst = max(all_errs)
    verdict = {
        "gate": GATE,
        "worst_abs_rel_error": worst[0],
        "worst_quantity": f"{worst[1]}.{worst[2]}",
        "worst_ka": worst[3],
        "pass": bool(worst[0] < GATE),
        "n_cases": len(entries),
    }

    comparison = {
        "case": "BEM-HULME-HEMISPHERE",
        "mission_id": 28614,
        "reference": {
            "citation": "Hulme (1982) J. Fluid Mech. 121:443-463, "
                        "wave-free multipole expansion",
            "implementation": "tensorbem.analytic.hulme_hemisphere_radiation",
            "terms": 144,
        },
        "solver": "tensorbem.free_surface_solver3d",
        "mesh": {
            "panels": 4 * 4**CASE_SUBDIVISIONS,
            "subdivisions": CASE_SUBDIVISIONS,
            "radius": RADIUS,
        },
        "normalisation": {
            "added_mass": "A / (rho * nabla), nabla = 2*pi*a^3/3 (exact)",
            "damping": "B / (rho * omega * nabla)",
            "excitation_force": "F / (rho * g * A * a^2)",
            "rao": "motion amplitude per unit incident-wave amplitude",
            "time_convention": "exp(-i*omega*t)",
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": __import__("numpy").__version__,
        },
        "cases": entries,
        "verdict": verdict,
    }

    out_path = out_dir / "comparison.json"
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # --- console summary (numbers read back from the emitted JSON) ----------
    print(f"wrote {out_path}")
    print(f"verdict: {'PASS' if verdict['pass'] else 'FAIL'} "
          f"(worst |rel err| = {verdict['worst_abs_rel_error']:.4%} "
          f"at {verdict['worst_quantity']}, ka={verdict['worst_ka']}, "
          f"gate = {GATE:.0%})")
    for e in entries:
        print(f"  ka={e['ka']:g}  A11 {e['added_mass']['A11']['rel_err']:+.3%} "
              f"A33 {e['added_mass']['A33']['rel_err']:+.3%} "
              f"B11 {e['damping']['B11']['rel_err']:+.3%} "
              f"B33 {e['damping']['B33']['rel_err']:+.3%} "
              f"RAO_h {e['rao']['heave']['rel_err']:+.3%} "
              f"RAO_s {e['rao']['surge']['rel_err']:+.3%}")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
