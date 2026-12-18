#!/usr/bin/env python3
"""Benchmark runner for BEM-ELLIPSOID-ROTATION.

Computes the rotational added moments of inertia (A44, A55, A66) of a
tri-axial ellipsoid rotating about each principal axis in an unbounded
inviscid fluid, and compares against the Lamb (1932) / Newman (1977)
closed-form solution.

Run:
    PYTHONPATH=src python3 benchmarks/BEM-ELLIPSOID-ROTATION/run.py \
        --a 1.5 --b 1.0 --c 0.75 --rho 1025 --subdivisions 2 3 4 5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Use installed tensorbem (editable from m32157)
# No need to modify sys.path; tensorbem is already importable

from tensorbem.analytic import (
    ellipsoid_added_moment_of_inertia,
    ellipsoid_volume,
)
from tensorbem.geometry3d import ellipsoid_mesh
from tensorbem.solver3d import compute_added_mass_matrix_3d

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_AXIS_NAMES = ("A44 (roll, x)", "A55 (pitch, y)", "A66 (yaw, z)")
_AXIS_KEYS = ("A44", "A55", "A66")
QUADRATURE_ORDER = 8


def _validate_semi_axes(semi_axes: tuple[float, float, float]) -> np.ndarray:
    axes = np.asarray(semi_axes, dtype=float)
    if axes.shape != (3,):
        raise ValueError("semi_axes must have three entries")
    if not np.isfinite(axes).all() or np.any(axes <= 0.0):
        raise ValueError("semi_axes must all be positive finite numbers")
    return axes


def run(
    subdivisions: int,
    semi_axes: tuple[float, float, float] = (1.5, 1.0, 0.75),
    density: float = 1025.0,
) -> dict:
    """Run the rotational-added-mass benchmark for one subdivision level."""
    axes = _validate_semi_axes(semi_axes)
    rho = float(density)

    # --- Mesh ---
    mesh = ellipsoid_mesh(subdivisions, axes)
    n_panels = mesh.panel_count
    print(f"  subdivisions={subdivisions}: {n_panels} panels, "
          f"V_mesh={mesh.volume:.6f}, V_exact={ellipsoid_volume(axes):.6f}")

    # --- BEM: full 6x6 added-mass matrix ---
    result = compute_added_mass_matrix_3d(
        mesh, density=rho, center=(0.0, 0.0, 0.0),
        quadrature_order=QUADRATURE_ORDER,
    )
    A = result.added_mass_matrix  # (6, 6)

    # --- Analytic reference ---
    A_ref = ellipsoid_added_moment_of_inertia(axes, rho)
    V_exact = ellipsoid_volume(axes)

    # --- Extract diagonal rotational entries ---
    got = np.diag(A)[3:6]  # A44, A55, A66

    # --- Relative errors ---
    rel_errors = np.abs(got - A_ref) / np.abs(A_ref)

    # --- Dimensionless normalisation ---
    a_max = float(np.max(axes))
    dimless_ref = A_ref / (rho * V_exact * a_max ** 2)
    dimless_got = got / (rho * V_exact * a_max ** 2)

    return {
        "subdivisions": int(subdivisions),
        "panels": int(n_panels),
        "vertices": int(mesh.vertex_count),
        "surface_area": float(mesh.surface_area),
        "volume_ratio": float(mesh.volume / V_exact),
        "quadrature_order": QUADRATURE_ORDER,
        "condition_number": float(result.condition_number),
        "max_rel_residual": float(result.max_relative_residual_l2),
        "symmetry_error": float(result.symmetry_error),
        "A44": {
            "got": float(got[0]),
            "ref": float(A_ref[0]),
            "rel_error": float(rel_errors[0]),
            "dimless_got": float(dimless_got[0]),
            "dimless_ref": float(dimless_ref[0]),
        },
        "A55": {
            "got": float(got[1]),
            "ref": float(A_ref[1]),
            "rel_error": float(rel_errors[1]),
            "dimless_got": float(dimless_got[1]),
            "dimless_ref": float(dimless_ref[1]),
        },
        "A66": {
            "got": float(got[2]),
            "ref": float(A_ref[2]),
            "rel_error": float(rel_errors[2]),
            "dimless_got": float(dimless_got[2]),
            "dimless_ref": float(dimless_ref[2]),
        },
        "full_A_matrix": A.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--a", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--c", type=float, default=0.75)
    parser.add_argument("--rho", type=float, default=1025.0)
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--output", type=Path, default=None,
                        help="write results JSON to this path")
    args = parser.parse_args()

    semi_axes = (args.a, args.b, args.c)
    all_results = []

    for sub in args.subdivisions:
        print(f"\n=== Subdivision {sub} ===")
        r = run(sub, semi_axes, args.rho)
        all_results.append(r)
        for idx, key in enumerate(_AXIS_KEYS):
            print(f"  {key}: got={r[key]['got']:.6f}, "
                  f"ref={r[key]['ref']:.6f}, "
                  f"rel_err={r[key]['rel_error']:.2e}")

    # --- Verdict: finest subdivision must pass ---
    rel_tol = 0.02
    finest = all_results[-1]
    all_pass = all(finest[k]["rel_error"] <= rel_tol for k in _AXIS_KEYS)

    verdict = "PASS" if all_pass else "FAIL"
    print(f"\n=== Verdict: {verdict} (rel_tol={rel_tol}) ===")
    for k in _AXIS_KEYS:
        status = "✓" if finest[k]["rel_error"] <= rel_tol else "✗"
        print(f"  {status} {k}: rel_err={finest[k]['rel_error']:.2e}")

    output = {
        "benchmark": "BEM-ELLIPSOID-ROTATION",
        "semi_axes": [float(x) for x in semi_axes],
        "density": args.rho,
        "quadrature_order": QUADRATURE_ORDER,
        "tolerance_rel": rel_tol,
        "verdict": verdict,
        "results": all_results,
    }

    rendered = json.dumps(output, indent=2, sort_keys=False, allow_nan=False)
    print(rendered)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
