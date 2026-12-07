#!/usr/bin/env python3
"""Cross-check study: same case matrix as run.py but with a ROBUST linear solve.

The production path (tensorbem.acoustic3d.solve_exterior_neumann) solves the
CHIEF-augmented system with np.linalg.lstsq (LAPACK gelsd), which returns a
non-minimising solution on the loong64 cluster nodes (boundary residual ~0.64
instead of ~2e-5; see diag_lstsq.py).  This script re-solves the identical
systems with the normal equations + np.linalg.solve (LAPACK gesv), which is
verified bit-identical across x86 and loong64, and asserts the residual.

This is a DIAGNOSTIC cross-check of the solver's BEM mathematics, NOT the
production path.  The mission verdict is based on run.py (production path).

    PYTHONPATH=src python3 benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/run_crosscheck.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

import run  # reuse case config, Mie reference, far-field quadrature

CASE = run.CASE
RADIUS = run.RADIUS
INCIDENT = run.INCIDENT
REL_TOL = run.REL_TOL


def robust_solve(mesh, k, q):
    """CHIEF-augmented system solved via normal equations + gesv, with residual guard."""
    layers = ac.assemble_helmholtz_layer_matrices(mesh, k)
    matrix = 0.5 * np.eye(layers.panel_count, dtype=np.complex128) - layers.double_layer
    rhs = -(layers.single_layer @ q)
    chief_pts = ac.interior_chief_points(mesh, 5)
    interior = ac.assemble_helmholtz_layer_matrices(mesh, k, targets=chief_pts)
    A = np.vstack([matrix, interior.double_layer])
    b = np.concatenate([rhs, interior.single_layer @ q])
    AH = A.conj().T
    phi = np.linalg.solve(AH @ A, AH @ b)
    res = float(np.linalg.norm(A @ phi - b) / np.linalg.norm(b))
    if res > 1e-3:
        raise RuntimeError(f"robust solve residual guard tripped: {res:.3e}")
    return phi, res


def main() -> int:
    refs = run.reference_table()
    print(f"reference self-check OK: {refs}")

    rows = []
    for spec in CASE["study"]["main"] + CASE["study"]["convergence"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        mesh = icosphere(sub, RADIUS)
        k = ka / RADIUS
        q = -1j * k * (mesh.normals @ INCIDENT) * np.exp(1j * k * (mesh.centroids @ INCIDENT))
        t0 = time.time()
        phi, res = robust_solve(mesh, k, q)
        t_solve = time.time() - t0
        sigma = run.far_field_sigma(mesh, k, phi, q)
        sigma_norm = sigma / (math.pi * RADIUS**2)
        ref = refs[ka]
        rel_err = abs(sigma_norm - ref) / ref
        rows.append({
            "ka": ka,
            "subdivisions": sub,
            "panel_count": int(mesh.panel_count),
            "sigma_over_pi_a2": sigma_norm,
            "ref_sigma_over_pi_a2": ref,
            "rel_error": rel_err,
            "pass": rel_err <= REL_TOL,
            "solve_time_s": round(t_solve, 2),
            "solve_residual": res,
        })
        print(f"XCHK  ka={ka:.1f} panels={int(mesh.panel_count):5d} "
              f"sigma/pi={sigma_norm:.6f} err={rel_err*100:.3f}% "
              f"[{'PASS' if rel_err <= REL_TOL else 'FAIL'}] ({t_solve:.1f}s)", flush=True)

    main_keys = {(s["ka"], s["subdivisions"]) for s in CASE["study"]["main"]}
    worst = max(r["rel_error"] for r in rows if (r["ka"], r["subdivisions"]) in main_keys)
    out = {
        "case": CASE["code"],
        "mode": "cross-check (normal equations + gesv; diagnostic, not the production path)",
        "rows": rows,
        "worst_rel_error_main": worst,
        "verdict_crosscheck": "PASS" if all(
            r["pass"] for r in rows if (r["ka"], r["subdivisions"]) in
            {(s["ka"], s["subdivisions"]) for s in CASE["study"]["main"]}
        ) else "FAIL",
    }
    (HERE / "results_crosscheck.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\ncross-check verdict: {out['verdict_crosscheck']} (worst main err {worst*100:.3f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
