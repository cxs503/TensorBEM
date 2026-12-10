#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-LOWKA (re-verified by mission 31302).

Case
----
Floating hemisphere (a = 1 m, flat face flush with the mean free surface, deep
water) forced to oscillate in surge (A11) and heave (A33).  The non-dimensional
added mass is ``A/(rho*nabla)`` with ``nabla = 2*pi*a^3/3`` the *exact*
displaced volume (never the mesh volume).

Reference
---------
Hulme (1982), J. Fluid Mech. 121:443-463 -- spherical wave-free multipole
expansion, re-derived in ``tensorbem.analytic.hulme_hemisphere_radiation`` and
evaluated at run time (no hand-typed digit).  Truncation ladder 48/96/144/192
terms is emitted as the reference self-convergence evidence.

What mission 31302 changed (and why)
------------------------------------
The driver committed by mission 30601 passed ``nu = ka**2`` to
``solve_radiation_3d``.  That argument is the *wavenumber* ``k`` (the solver
forms ``omega = sqrt(g*nu)``, so ``nu = omega^2/g = k = ka/a``), hence the old
driver solved the radiation problem at ``k = ka^2`` instead of ``k = ka``: a
factor 20 too small at ka = 0.05 and a factor 2 too small at ka = 0.5.  Every
number in the old ``results.json``/``verdict.json`` therefore belongs to a
different frequency than the one the case declares, and the "PASS" of 30601
was an artefact of that mis-specification (it compared ``k = ka^2`` against a
reference evaluated at ``ka``).  The verified band harness
(``tensorbem.benchmarks.hulme_hemisphere_case``) has always used
``nu = ka / RADIUS``; this driver now uses the same convention, and the
interior CHIEF null-field equations (``chief_points="auto"``) that the same
harness uses.

Predeclared gates (fixed before the run, never relaxed afterwards)
-------------------------------------------------------------------
G1 ``A11/A33_within_5pct``    every declared ka, both quantities:
                             |rel err| <= 0.05 against the Hulme series.
G2 ``geometry_precondition``  |nabla_mesh/nabla - 1| < 2 % and
                             |A_wp,mesh/(pi a^2) - 1| < 2 % on the case mesh.
G3 ``reference_self_converged`` the 144 -> 192 term drift of the reference is
                             at least 20x below the 5 % gate (< 2.5e-3) at
                             every declared ka.
G4 ``refinement_does_not_worsen`` the 256-panel rung may not be worse than the
                             1024-panel rung at any declared ka (h-refinement
                             sanity of the graded mesh).
G5 ``zero_frequency_endpoint`` the solver's ka -> 0 heave added mass must
                             approach the *even-mode (rigid-lid) double-body
                             series* value 0.830954 (in-repo independent
                             benchmark ``benchmarks/verified/
                             bem_rigid_lid_hemisphere``), not the 8/9 = 0.8889
                             figure that appears in the 30601 case text: the
                             rigid-lid endpoint of a *floating* hemisphere is
                             0.830954, and the old "A11 -> 0 by symmetry" claim
                             is contradicted by the same series (A11 -> 0.5).

Stopping rule: the run reports FAIL if any gate fails; no threshold is
relaxed after inspecting results, and no reference value is edited.

Reproduce
---------
    PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py \
        --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _cand in (REPO_ROOT / "TensorBEM" / "src", REPO_ROOT / "src"):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from tensorbem.analytic import hulme_hemisphere_radiation
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

# --- case definition (frozen) ---------------------------------------------
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
NABLA = 2.0 * math.pi * RADIUS**3 / 3.0   # exact displaced volume of the hemisphere
KA_VALUES = (0.05, 0.1, 0.2, 0.5)
CASE_SUBDIVISIONS = 4      # 4 * 4**4 = 1024 constant panels
COARSE_SUBDIVISIONS = 3    # 4 * 4**3 = 256 panels (h-refinement control)
REF_TERMS = 144
REF_LADDER = (48, 96, 144, 192)
REF_QUAD_ORDER = 288
REL_TOL = 0.05
GEOM_TOL = 0.02
REF_DRIFT_TOL = 0.05 / 20.0
ZERO_KA = (0.005, 0.01, 0.02)          # ka -> 0 endpoint probe
RIGID_LID_REF = 0.8309541475908423      # even-mode double-body series (in-repo)


def nu_for_ka(ka: float, radius: float = RADIUS) -> float:
    """Wavenumber argument of :func:`solve_radiation_3d`.

    The solver forms ``omega = sqrt(g * nu)`` and the deep-water dispersion
    ``omega^2 = g k`` gives ``nu = k = ka / a``.  Getting this wrong (e.g.
    ``nu = ka**2``) silently solves a *different* frequency.
    """
    return ka / radius


def _reference(ka: float, n_terms: int = REF_TERMS) -> dict[str, float]:
    ref = hulme_hemisphere_radiation(
        ka,
        radius=RADIUS,
        amplitude=1.0,
        density=DENSITY,
        gravity=GRAVITY,
        n_terms=n_terms,
        quad_order=max(2 * n_terms, REF_QUAD_ORDER),
    )
    return {
        "A11_dimless": float(ref.surge_added_mass_dimless),
        "A33_dimless": float(ref.heave_added_mass_dimless),
    }


def _solve_cell(ka: float, subdivisions: int, *, chief: bool = True) -> dict[str, Any]:
    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    nu = nu_for_ka(ka)
    t0 = time.time()
    ops = assemble_free_surface_operators_3d(
        mesh, nu, chief_points="auto" if chief else None
    )
    rad = solve_radiation_3d(
        mesh,
        nu,
        modes=(0, 2),
        density=DENSITY,
        gravity=GRAVITY,
        operators=ops,
    )
    norm = DENSITY * NABLA
    out: dict[str, Any] = {
        "ka": float(ka),
        "nu": float(nu),
        "nu_convention": "nu = k = ka/a  (solver: omega = sqrt(g*nu), dispersion omega^2 = g k)",
        "subdivisions": int(subdivisions),
        "panels": int(mesh.panel_count),
        "chief": bool(chief),
        "condition_number": float(ops.condition_number),
        "relative_residual": float(rad.relative_residual),
        "mesh_volume": float(mesh.volume),
        "mesh_waterplane_area": float(mesh.waterplane_area),
        "A11_dimless": float(rad.added_mass[0, 0]) / norm,
        "A33_dimless": float(rad.added_mass[1, 1]) / norm,
        "wall_seconds": time.time() - t0,
    }
    ref = _reference(ka)
    out["reference"] = ref
    for q in ("A11", "A33"):
        out[f"err_{q}"] = abs(out[f"{q}_dimless"] - ref[f"{q}_dimless"]) / abs(
            ref[f"{q}_dimless"]
        )
    return out


def _legacy_cell(ka: float, subdivisions: int = CASE_SUBDIVISIONS) -> dict[str, Any]:
    """The 30601 driver convention (``nu = ka**2``) -- kept as the control arm."""
    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    nu = ka**2
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(
        mesh, nu, modes=(0, 2), density=DENSITY, gravity=GRAVITY, operators=ops
    )
    norm = DENSITY * NABLA
    ref = _reference(ka)
    out = {
        "ka": float(ka),
        "nu": float(nu),
        "ka_actually_solved": float(nu * RADIUS),
        "A11_dimless": float(rad.added_mass[0, 0]) / norm,
        "A33_dimless": float(rad.added_mass[1, 1]) / norm,
        "reference": ref,
    }
    for q in ("A11", "A33"):
        out[f"err_{q}"] = abs(out[f"{q}_dimless"] - ref[f"{q}_dimless"]) / abs(
            ref[f"{q}_dimless"]
        )
    return out


def run_case(out_dir: Path) -> tuple[int, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": platform.node(),
        "machine": platform.machine(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print(f"[env] {env}")
    print(f"[case] ka={KA_VALUES} panels={4 * 4 ** CASE_SUBDIVISIONS} "
          f"rel_tol={REL_TOL} nu={nu_for_ka(KA_VALUES[0]):.4g} (k = ka/a)")

    # --- graded cells on the case mesh ----------------------------------
    cells: list[dict[str, Any]] = []
    for ka in KA_VALUES:
        cell = _solve_cell(ka, CASE_SUBDIVISIONS)
        cells.append(cell)
        print(
            f"  ka={ka:<5g} panels={cell['panels']:<5d} cond={cell['condition_number']:.2f} "
            f"resid={cell['relative_residual']:.2e} "
            f"A11={cell['A11_dimless']:.6f} (err {cell['err_A11']:.3%}) "
            f"A33={cell['A33_dimless']:.6f} (err {cell['err_A33']:.3%}) "
            f"[{cell['wall_seconds']:.1f}s]",
            flush=True,
        )

    # --- G4 control: coarse rung ----------------------------------------
    coarse = []
    for ka in KA_VALUES:
        c = _solve_cell(ka, COARSE_SUBDIVISIONS)
        coarse.append(c)
        print(f"  [coarse] ka={ka:<5g} panels={c['panels']:<5d} "
              f"A11 err {c['err_A11']:.3%} A33 err {c['err_A33']:.3%}", flush=True)

    # --- G5 control: zero-frequency endpoint ----------------------------
    endpoint = []
    for ka in ZERO_KA:
        c = _solve_cell(ka, COARSE_SUBDIVISIONS)
        c["err_vs_rigid_lid_series"] = (
            c["A33_dimless"] - RIGID_LID_REF
        ) / RIGID_LID_REF
        endpoint.append(c)
        print(f"  [ka->0] ka={ka:<6g} A33={c['A33_dimless']:.6f} "
              f"(rigid-lid series {RIGID_LID_REF:.6f}, "
              f"err {c['err_vs_rigid_lid_series']:+.3%})", flush=True)

    # --- G3 control: reference truncation ladder -------------------------
    ladder = []
    for ka in KA_VALUES:
        vals = {n: _reference(ka, n) for n in REF_LADDER}
        drift = max(
            abs(vals[192][q] - vals[144][q]) / abs(vals[192][q])
            for q in ("A11_dimless", "A33_dimless")
        )
        ladder.append(
            {
                "ka": float(ka),
                "values": {str(n): vals[n] for n in REF_LADDER},
                "drift_144_to_192": float(drift),
            }
        )
        print(f"  [ref] ka={ka:<5g} 144->192 drift {drift:.3e}", flush=True)

    # --- legacy control arm (the 30601 driver convention) ----------------
    legacy = [_legacy_cell(ka) for ka in KA_VALUES]

    # --- gates -----------------------------------------------------------
    worst_err = max(max(c["err_A11"], c["err_A33"]) for c in cells)
    worst_cell = max(
        ((c, q) for c in cells for q in ("A11", "A33")),
        key=lambda cq: cq[0][f"err_{cq[1]}"],
    )
    geom = {
        "nabla_mesh_rel": abs(cells[0]["mesh_volume"] / NABLA - 1.0),
        "waterplane_rel": abs(
            cells[0]["mesh_waterplane_area"] / (math.pi * RADIUS**2) - 1.0
        ),
    }
    refinement = []
    for c, cr in zip(cells, coarse):
        refinement.append(
            {
                "ka": c["ka"],
                "coarse_worst": max(cr["err_A11"], cr["err_A33"]),
                "case_worst": max(c["err_A11"], c["err_A33"]),
                "pass": max(cr["err_A11"], cr["err_A33"]) >= max(c["err_A11"], c["err_A33"]),
            }
        )
    endpoint_worst = max(abs(e["err_vs_rigid_lid_series"]) for e in endpoint)
    ref_drift_worst = max(l["drift_144_to_192"] for l in ladder)

    gates = {
        "G1_A11_A33_within_5pct": {
            "criterion": "|rel err| <= 0.05 for A11 and A33 at every declared ka",
            "measured": float(worst_err),
            "worst_cell": {"ka": worst_cell[0]["ka"], "quantity": worst_cell[1]},
            "pass": bool(worst_err <= REL_TOL),
        },
        "G2_geometry_precondition": {
            "criterion": "|nabla_mesh/nabla - 1| < 2 % and |A_wp/(pi a^2) - 1| < 2 %",
            "measured": geom,
            "pass": bool(
                geom["nabla_mesh_rel"] < GEOM_TOL and geom["waterplane_rel"] < GEOM_TOL
            ),
        },
        "G3_reference_self_converged": {
            "criterion": "144 -> 192 term drift < 2.5e-3 at every ka (20x below the gate)",
            "measured": float(ref_drift_worst),
            "pass": bool(ref_drift_worst < REF_DRIFT_TOL),
        },
        "G4_refinement_does_not_worsen": {
            "criterion": "256-panel rung is not worse than the 1024-panel rung at any ka",
            "measured": refinement,
            "pass": bool(all(r["pass"] for r in refinement)),
        },
        "G5_zero_frequency_endpoint": {
            "criterion": (
                "solver ka->0 heave added mass approaches the even-mode rigid-lid "
                "double-body series 0.830954 within 5 % (the 8/9 = 0.8889 figure in the "
                "30601 case text is not the floating-hemisphere endpoint)"
            ),
            "measured": float(endpoint_worst),
            "reference": RIGID_LID_REF,
            "pass": bool(endpoint_worst <= REL_TOL),
        },
    }
    verdict_pass = all(g["pass"] for g in gates.values())

    results = {
        "case_code": "BEM-HULME-HEMISPHERE-LOWKA",
        "mission_id": 31302,
        "environment": env,
        "constants": {
            "radius_m": RADIUS,
            "density_kg_m3": DENSITY,
            "gravity_m_s2": GRAVITY,
            "nabla_exact_m3": NABLA,
            "ka_values": list(KA_VALUES),
            "case_panels": 4 * 4 ** CASE_SUBDIVISIONS,
            "coarse_panels": 4 * 4 ** COARSE_SUBDIVISIONS,
            "rel_tol": REL_TOL,
            "ref_n_terms": REF_TERMS,
            "ref_ladder": list(REF_LADDER),
            "ref_quad_order": REF_QUAD_ORDER,
        },
        "cells": cells,
        "coarse_cells": coarse,
        "zero_ka_probe": endpoint,
        "reference_ladder": ladder,
        "legacy_nu_arm": legacy,
        "gates": gates,
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    verdict = {
        "mission_id": 31302,
        "round": 1,
        "case_code": "BEM-HULME-HEMISPHERE-LOWKA",
        "verdict": "PASS" if verdict_pass else "FAIL",
        "headline": (
            f"{'PASS' if verdict_pass else 'FAIL'} - TensorBEM floating-hemisphere "
            f"radiation (A11/A33) vs the Hulme (1982) wave-free multipole reference, "
            f"ka in {list(KA_VALUES)}, worst |rel err| = {worst_err:.4%} "
            f"(gate {REL_TOL:.0%})"
        ),
        "fail_stage": None if verdict_pass else "graded_cells_vs_hulme_reference",
        "failure_reason": (
            None
            if verdict_pass
            else "at least one predeclared gate failed; see gates and cells"
        ),
        "reference": {
            "source": (
                "Hulme (1982) J. Fluid Mech. 121:443-463, spherical wave-free "
                "multipole expansion, re-derived in tensorbem.analytic."
                "hulme_hemisphere_radiation and evaluated at run time"
            ),
            "n_terms": REF_TERMS,
            "quad_order": REF_QUAD_ORDER,
            "note": (
                "the reference is Hulme's *method* re-derived in-repo; the printed "
                "digits of Hulme (1982) are not transcribed anywhere (paywalled), "
                "so 'reference' means the method, cross-checked by the third-party "
                "capytaine axis in study_m31302.json"
            ),
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": (
                "A11/(rho*nabla) and A33/(rho*nabla) at every ka in "
                f"{list(KA_VALUES)} vs the Hulme (1982) multipole series"
            ),
        },
        "got": {
            f"A{q[1:]}_ka{str(c['ka']).replace('.', 'p')}": c[f"{q}_dimless"]
            for c in cells
            for q in ("A11", "A33")
        },
        "rel_error": {
            f"A{q[1:]}_ka{str(c['ka']).replace('.', 'p')}": c[f"err_{q}"]
            for c in cells
            for q in ("A11", "A33")
        },
        "worst_rel_error": float(worst_err),
        "gates": gates,
        "repro_cmd": (
            "PYTHONPATH=src python3 "
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py "
            "--out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA"
        ),
        "artifacts": [
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/results.json",
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/verdict.json",
            "TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.json",
            "docs/m31302/REPORT.md",
        ],
        "notes": (
            "The 30601 driver passed nu = ka**2 to solve_radiation_3d, whose nu is "
            "the wavenumber k (omega = sqrt(g*nu)); the old numbers were produced at "
            "k = ka^2 and compared against a reference evaluated at ka. This run uses "
            "nu = ka/a with the interior CHIEF equations, as the verified band "
            "harness tensorbem.benchmarks.hulme_hemisphere_case always has."
        ),
    }
    (out_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[gates] " + "  ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in gates.items()))
    print(f"[verdict] {verdict['verdict']}  worst |rel err| = {worst_err:.4%}")
    return (0 if verdict_pass else 1), verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    code, _ = run_case(out_dir)
    return code


if __name__ == "__main__":
    sys.exit(main())
