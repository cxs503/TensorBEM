#!/usr/bin/env python3
"""Benchmark runner for BEM-QTF-DRIFT-DIAG (round 2, m35219).

Verifies the second-order QTF diagonal (near-field mean drift) of a fixed
bottom-mounted vertical circular cylinder against the MacCamy-Fuchs closed form.

Round-1 defect (m35201, reviewed FAIL by m35210)
-------------------------------------------------
The round-1 runner computed BOTH the reference and the "got" value with
``tensorbem.cylinder_qtf.pair_integrals`` -- a function graded against itself
(rel_error = 0.0 by construction).  The 3-D BEM solver was never invoked.

This round
---------
The "got" value is now produced by the *real* 3-D free-surface BEM solver
(:func:`tensorbem.free_surface_solver3d.solve_diffraction_3d`):

  1. a waterline-truncated bottom-mounted cylinder mesh
     (:func:`tensorbem.drift.bottom_mounted_cylinder_mesh`, geometric z-grading,
     depth = depth_factor / k so the bottom-cap truncation is O(exp(-depth*k))
     and negligible),
  2. the first-order diffraction solve (Kelvin Green's function, CHIEF rows),
  3. the Pinkster near-field mean-drift assembly on the BEM panels,

      T_xx(ka,ka) = (1/4) Int_S (grad_S phi . grad_S phi*) n_x dS
                     - (1/4) g Int_WL zeta zeta* n_x dl ,

   with the surface (quadratic-pressure) term from the recovered tangential
   gradient and the waterline term from the BEM elevation
   ``zeta = i omega phi / g`` -- the same assembly the closed form collapses
   onto (see :mod:`tensorbem.cylinder_qtf`).

The reference values are read from ``case.json`` (MacCamy-Fuchs closed form,
machine precision); they are NOT recomputed here, so the comparison is
BEM-vs-closed-form, not a tautology.

Run::

    PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-DIAG/run.py \
        --out benchmarks/BEM-QTF-DRIFT-DIAG/results.json --method nodal
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.cylinder_qtf import pair_integrals  # noqa: E402  (reference only)
from tensorbem.drift import (  # noqa: E402
    bottom_mounted_cylinder_mesh,
    panel_surface_gradient,
)
from tensorbem.free_surface_solver3d import solve_diffraction_3d  # noqa: E402
from tensorbem.qtf_drift import _resolve_normals, waterline_elevations  # noqa: E402

#: depth = DEPTH_FACTOR / k  (bottom-cap truncation ~ exp(-DEPTH_FACTOR))
DEPTH_FACTOR = 12.0

#: (n_theta, n_z) ladder.  The primary level is the finest; the coarse level
#: exists so the verdict can report a two-point convergence trend.
MESH_LEVELS = {
    "coarse": (32, 12),
    "primary": (40, 14),
    "fine": (48, 16),
}


def diagonal_qtf_bem(
    ka: float,
    n_theta: int,
    n_z: int,
    *,
    radius: float = 1.0,
    gravity: float = 9.80665,
    depth_factor: float = DEPTH_FACTOR,
    method: str = "nodal",
):
    """Diagonal QTF ``T_xx(ka, ka)`` (per unit rho, per A^2) from a BEM solve.

    Returns a dict with the total, the surface/waterline split, the mesh size,
    the solve diagnostics and the wall-clock time.
    """
    a = float(radius)
    k = ka / a
    depth = depth_factor / k
    mesh = bottom_mounted_cylinder_mesh(a, depth, n_theta=n_theta, n_z=n_z)
    t0 = time.time()
    res = solve_diffraction_3d(mesh, k, wave_angle=0.0, amplitude=1.0)
    solve_s = time.time() - t0

    normals = _resolve_normals(mesh)
    areas = np.asarray(mesh.areas, dtype=float)
    phi = np.asarray(res.total_potential, dtype=np.complex128)

    # Surface (quadratic-pressure) term: (1/4) Int_S |grad_S phi|^2 n_x dS.
    grad = panel_surface_gradient(mesh, phi, method=method)
    grad = grad - np.einsum("pi,pi->p", grad, normals)[:, None] * normals
    grad_dot = np.sum(grad * np.conj(grad), axis=1)  # |grad_S phi|^2 per panel
    i1 = complex(np.sum(grad_dot * areas * normals[:, 0]))
    t_surface = 0.25 * i1

    # Waterline term: -(1/4) g Int_WL zeta zeta* n_x dl.
    elev = waterline_elevations(mesh, phi, wavenumber=float(k), gravity=gravity)
    lengths = elev["lengths"]
    wl_normals = elev["normals"]
    zeta = elev["elevation"]
    i2 = complex(np.sum(zeta * np.conj(zeta) * lengths * wl_normals[:, 0]))
    t_wl = -0.25 * gravity * i2

    t_total = t_surface + t_wl
    return {
        "ka": float(ka),
        "n_theta": int(n_theta),
        "n_z": int(n_z),
        "panels": int(mesh.panel_count),
        "depth": float(depth),
        "T_xx": float(t_total.real),
        "T_xx_imag": float(t_total.imag),
        "abs_T_xx": float(abs(t_total)),
        "surface_term": float(t_surface.real),
        "waterline_term": float(t_wl.real),
        "solve_seconds": float(solve_s),
        "condition_number": float(res.condition_number),
        "relative_residual": float(res.relative_residual),
        "solve_method": str(res.solve_method),
        "scattered_norm": float(np.linalg.norm(res.scattered_potential)),
        "incident_norm": float(np.linalg.norm(res.incident_potential)),
    }


def _ref_by_ka(case: dict) -> dict:
    """Reference values keyed by ka, read from case.json (NOT recomputed)."""
    out = {}
    for r in case["ref"]:
        ka_str = r["quantity"].split("ka=")[-1].strip()
        out[float(ka_str)] = float(r["value"])
    return out


def run_case(case: dict, *, method: str = "nodal", levels=None, verbose: bool = True) -> dict:
    """Run the full benchmark: BEM diagonal QTF vs the case.json reference."""
    ka_values = case["params"]["ka_values"]
    radius = case["params"]["radius_m"]
    gravity = case["params"]["g_m_s2"]
    rel_tol = case["tolerance"]["rel_tol"]
    ref_by_ka = _ref_by_ka(case)
    levels = levels or list(MESH_LEVELS.keys())

    per_ka = {}
    for ka in ka_values:
        ref = ref_by_ka[float(ka)]
        level_results = {}
        for level in levels:
            n_theta, n_z = MESH_LEVELS[level]
            if verbose:
                print(f"  ka={ka} level={level} ({n_theta}x{n_z})", flush=True)
            r = diagonal_qtf_bem(
                ka, n_theta, n_z, radius=radius, gravity=gravity, method=method
            )
            r["reference"] = ref
            r["rel_error"] = float(abs(r["abs_T_xx"] - abs(ref)) / abs(ref))
            r["passed"] = bool(r["rel_error"] <= rel_tol)
            level_results[level] = r
            if verbose:
                print(
                    f"    panels={r['panels']} T_xx={r['T_xx']:.6f} "
                    f"(surf {r['surface_term']:.4f} + wl {r['waterline_term']:.4f}) "
                    f"ref={ref:.6f} rel_err={r['rel_error']:.3%} "
                    f"{'PASS' if r['passed'] else 'FAIL'} "
                    f"({r['solve_seconds']:.1f}s)",
                    flush=True,
                )
        per_ka[str(ka)] = {"reference": ref, "levels": level_results}

    # Grade on the primary (finest-by-default) level.
    primary = levels[-1]
    all_pass = all(
        per_ka[str(ka)]["levels"][primary]["passed"] for ka in ka_values
    )
    return {
        "benchmark": case["code"],
        "title": case["title"],
        "round": 2,
        "mission": "m35219",
        "method": method,
        "depth_factor": DEPTH_FACTOR,
        "mesh_levels": {k: list(v) for k, v in MESH_LEVELS.items()},
        "params": {
            "ka_values": ka_values,
            "radius": radius,
            "gravity": gravity,
            "density": case["params"]["rho_kg_m3"],
            "m_max": case["params"]["m_max"],
            "n_theta_ref": case["params"]["n_theta"],
            "gradient_method": method,
        },
        "per_ka": per_ka,
        "primary_level": primary,
        "all_pass": bool(all_pass),
        "route": {
            "got": "tensorbem.free_surface_solver3d.solve_diffraction_3d (real 3-D BEM)",
            "ref": "case.json (MacCamy-Fuchs closed form, machine precision; NOT recomputed)",
            "assembly": "Pinkster near-field: (1/4)Int_S|grad_S phi|^2 n_x dS - (1/4)g Int_WL zeta^2 n_x dl",
        },
    }


def write_verdict(study: dict, case: dict, out_dir: Path, mission_id: int) -> dict:
    """Write verdict.json in the validation-mission format."""
    primary = study["primary_level"]
    got, rel_error, ref_out = {}, {}, {}
    for ka_str, blk in study["per_ka"].items():
        r = blk["levels"][primary]
        got[ka_str] = {"ka": r["ka"], "T_xx_per_rho_A2": r["T_xx"],
                       "abs_T_xx": r["abs_T_xx"], "panels": r["panels"]}
        rel_error[ka_str] = r["rel_error"]
        ref_out[ka_str] = {"ka": r["ka"], "T_xx_per_rho_A2": blk["reference"],
                           "unit": "m^2/s^2 (per unit rho, per A^2)"}
    verdict = "PASS" if study["all_pass"] else "FAIL"
    out = {
        "mission_id": mission_id,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "source": "tensorbem.cylinder_qtf.pair_integrals (MacCamy-Fuchs modes, "
                      "machine precision); values read from case.json, not recomputed",
            "values": ref_out,
        },
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-DIAG/run.py "
            "--out benchmarks/BEM-QTF-DRIFT-DIAG/results.json --method nodal"
        ),
        "artifacts": [
            "benchmarks/BEM-QTF-DRIFT-DIAG/case.json",
            "benchmarks/BEM-QTF-DRIFT-DIAG/run.py",
            "benchmarks/BEM-QTF-DRIFT-DIAG/results.json",
        ],
        "notes": (
            f"Round 2 (m35219): the 'got' diagonal QTF is now computed by the real "
            f"3-D free-surface BEM solver (solve_diffraction_3d) on a "
            f"bottom-mounted-cylinder mesh (depth={study['depth_factor']}/k) with the "
            f"nodal surface-gradient recovery; the reference is the MacCamy-Fuchs "
            f"closed form read from case.json. Graded on the '{primary}' level "
            f"({MESH_LEVELS[primary][0]}x{MESH_LEVELS[primary][1]})."
        ),
    }
    path = out_dir / "verdict.json"
    path.write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None,
                        help="output file (default: <case dir>/results.json)")
    parser.add_argument("--method", default="nodal", choices=["nodal", "mls"])
    parser.add_argument("--levels", nargs="+", default=list(MESH_LEVELS.keys()))
    parser.add_argument("--mission-id", type=int, default=35219)
    parser.add_argument("--no-verdict", action="store_true")
    args = parser.parse_args(argv)

    case_dir = Path(__file__).resolve().parent
    case = json.loads((case_dir / "case.json").read_text())
    study = run_case(case, method=args.method, levels=args.levels)

    out_path = Path(args.out) if args.out else case_dir / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(study, indent=2, sort_keys=True))
    print(f"wrote {out_path}", flush=True)

    if not args.no_verdict:
        v = write_verdict(study, case, out_path.parent, args.mission_id)
        print(f"verdict: {v['verdict']}  rel_error={v['rel_error']}", flush=True)

    return 0 if study["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
