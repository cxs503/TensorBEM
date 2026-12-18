#!/usr/bin/env python3
"""Run BEM-EXTERIOR-HARMONIC-ELLIPSOID benchmark case (one-click reproduce).

Exterior 3-D Laplace Neumann BEM on an ellipsoid (a,b,c)=(1.5,1.0,0.75) m:
manufactured Kelvin-transform harmonics (l=1,2,3) and Gauss flux conservation.

The exact normal derivative of the decaying homogeneous harmonic

    psi_l(x) = h_l(x) / r^(2l+1),   r^2 = x^2 + y^2 + z^2

(Kelvin transform of the in-repo solid harmonic h_l) is imposed on the
surface as the fluid-domain normal derivative

    q_e = -grad(psi_l) . n_body

with n_body the outward triangle normal (so n_e = -n_body is the fluid-domain
normal).  The second-kind exterior Neumann BEM

    (1/2 I - H) u = S q_e

must recover the surface potential u = psi_l|_Gamma, reproduce psi_l at
exterior probes, and conserve the zero net flux (Gauss law) to
discretisation accuracy -- a manufactured-solution test on a non-spherical
3-D body with angular content up to degree 3.

All reference numbers are computed here from the closed-form Kelvin transform
(no hand-typed values): psi_l and grad(psi_l) are evaluated with
``tensorbem.analytic.solid_harmonic`` and the exact gradient identity

    grad(psi_l) = grad(h_l)/r^(2l+1) - (2l+1) h_l x / r^(2l+3).
"""

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
from tensorbem.analytic import solid_harmonic, solid_harmonic_degree
from tensorbem.geometry3d import ellipsoid_mesh
from tensorbem.solver3d import (
    solve_laplace_surface_neumann,
    evaluate_surface_field,
)

#: Default harmonic name per degree (matches the case spec).
HARMONICS_BY_DEGREE = {1: "z", 2: "2z2-x2-y2", 3: "z(2z2-3x2-3y2)"}

#: Default exterior probe points (all outside the ellipsoid).
DEFAULT_PROBES = np.array(
    [
        [0.0, 0.0, 2.5],
        [1.7677669529663687, 0.0, 1.7677669529663687],
        [2.5, 0.0, 0.0],
        [0.0, 0.0, 4.0],
    ]
)


def kelvin_field(name: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(psi_l, grad(psi_l), l)`` for the Kelvin transform at ``points``.

    ``psi_l = h_l / r^(2l+1)`` with ``h_l`` the registered solid harmonic and
    ``grad(psi_l) = grad(h_l)/r^(2l+1) - (2l+1) h_l x / r^(2l+3)``.
    """
    degree = solid_harmonic_degree(name)
    values, gradients = solid_harmonic(name, points)
    radius = np.linalg.norm(points, axis=1)
    psi = values / radius ** (2 * degree + 1)
    grad_psi = (
        gradients / radius[:, None] ** (2 * degree + 1)
        - (2 * degree + 1) * values[:, None] * points / radius[:, None] ** (2 * degree + 3)
    )
    return psi, grad_psi, int(degree)


def run_case(
    name: str,
    subdivisions: int,
    semi_axes: tuple[float, float, float],
    probes: np.ndarray,
) -> dict:
    """Solve one harmonic case and report the manufactured-solution metrics."""
    mesh = ellipsoid_mesh(subdivisions, semi_axes)
    centroids = mesh.centroids

    # Exact exterior field and its fluid-domain normal derivative on the mesh.
    psi_exact, grad_psi, degree = kelvin_field(name, centroids)
    q_e = -np.sum(grad_psi * mesh.normals, axis=1)

    # Second-kind exterior Neumann BEM: (1/2 I - H) u = S q_e.
    result = solve_laplace_surface_neumann(mesh, q_e)
    u_num = result.boundary_values

    # Recovered surface potential: relative L2 error (area-weighted).
    surface_error = u_num - psi_exact
    surface_reference = float(np.sqrt(np.sum(mesh.areas * psi_exact**2)))
    surface_rel_l2 = float(
        np.sqrt(np.sum(mesh.areas * surface_error**2)) / surface_reference
    )

    # Exterior probe field: reproduce psi_l at the probes.
    psi_probe, _, _ = kelvin_field(name, probes)
    field = evaluate_surface_field(mesh, result, probes, domain="exterior")
    probe_error = field - psi_probe
    probe_reference = float(np.sqrt(np.sum(psi_probe**2)))
    probe_rel_l2 = float(np.sqrt(np.sum(probe_error**2)) / probe_reference)

    # Per-probe relative error (only where the exact value is non-zero).
    per_probe = []
    for index, (point, exact, got) in enumerate(zip(probes, psi_probe, field)):
        rel = None if abs(exact) <= 1.0e-15 else float(abs(got - exact) / abs(exact))
        per_probe.append(
            {
                "probe": [float(value) for value in point],
                "exact": float(exact),
                "bem": float(got),
                "abs_error": float(abs(got - exact)),
                "rel_error": rel,
            }
        )

    # Gauss flux conservation: net flux of the manufactured data.
    net_flux = float(np.sum(q_e * mesh.areas))
    flux_scale = float(np.sum(np.abs(q_e) * mesh.areas))
    flux_ratio = float(abs(net_flux) / flux_scale) if flux_scale > 0.0 else 0.0

    return {
        "benchmark": "BEM-EXTERIOR-HARMONIC-ELLIPSOID",
        "harmonic": name,
        "degree": degree,
        "subdivisions": int(subdivisions),
        "panels": mesh.panel_count,
        "vertices": mesh.vertex_count,
        "h_max": mesh.h_max,
        "h_mean": mesh.h_mean,
        "surface_area": mesh.surface_area,
        "surface_potential_rel_l2_error": surface_rel_l2,
        "surface_potential_rmse": float(np.sqrt(np.mean(surface_error**2))),
        "surface_potential_max_abs_error": float(np.max(np.abs(surface_error))),
        "probe_field_rel_l2_error": probe_rel_l2,
        "probe_field_rmse": float(np.sqrt(np.mean(probe_error**2))),
        "probe_field_max_abs_error": float(np.max(np.abs(probe_error))),
        "per_probe": per_probe,
        "net_flux": net_flux,
        "flux_ratio": float(flux_ratio),
        "condition_number": result.condition_number,
        "relative_residual_l2": result.relative_residual_l2,
        "double_layer_row_sum_error": result.double_layer_row_sum_error,
    }


def _observed_order(previous: dict, current: dict, metric: str) -> float | None:
    """Log-ratio convergence order between two refinement levels."""
    if (
        previous[metric] > 0.0
        and current[metric] > 0.0
        and previous["h_max"] > current["h_max"]
    ):
        return float(
            math.log(previous[metric] / current[metric])
            / math.log(previous["h_max"] / current["h_max"])
        )
    return None


def run(
    subdivisions: list[int],
    degrees: list[int],
    semi_axes: tuple[float, float, float],
    probes: np.ndarray | None = None,
) -> dict:
    """Run every requested harmonic at every requested mesh level."""
    axes = tuple(float(value) for value in semi_axes)
    if len(axes) != 3 or not all(math.isfinite(value) and value > 0.0 for value in axes):
        raise ValueError("semi_axes must be three positive finite numbers")
    levels = sorted({int(value) for value in subdivisions})
    if not levels:
        raise ValueError("at least one subdivision level is required")
    selected = [HARMONICS_BY_DEGREE[int(value)] for value in degrees]
    if not selected:
        raise ValueError("at least one harmonic degree is required")
    probe_points = DEFAULT_PROBES if probes is None else np.asarray(probes, dtype=float)

    cases: dict[str, dict] = {}
    for name in selected:
        rows = [run_case(name, level, axes, probe_points) for level in levels]
        for index, row in enumerate(rows):
            for metric in (
                "surface_potential_rel_l2_error",
                "probe_field_rel_l2_error",
                "flux_ratio",
            ):
                order = None
                if index:
                    order = _observed_order(rows[index - 1], row, metric)
                row[metric + "_order"] = order
        cases[name] = {
            "results": rows,
            "checks": {
                "surface_potential_rel_l2_error_decreases": all(
                    later["surface_potential_rel_l2_error"]
                    < earlier["surface_potential_rel_l2_error"]
                    for earlier, later in zip(rows, rows[1:])
                ),
                "probe_field_rel_l2_error_decreases": all(
                    later["probe_field_rel_l2_error"]
                    < earlier["probe_field_rel_l2_error"]
                    for earlier, later in zip(rows, rows[1:])
                ),
                "flux_ratio_decreases": all(
                    later["flux_ratio"] < earlier["flux_ratio"]
                    for earlier, later in zip(rows, rows[1:])
                ),
            },
        }

    return {
        "schema_version": 1,
        "study": "tensorbem_exterior_harmonic_ellipsoid",
        "levels": levels,
        "refinement_comparisons": len(levels) - 1,
        "degrees": [int(value) for value in degrees],
        "semi_axes_m": list(axes),
        "probe_count": int(len(probe_points)),
        "probe_points_m": [[float(value) for value in point] for point in probe_points],
        "cases": cases,
        "scope": (
            "Exterior 3-D Laplace Neumann problems on a flat-faceted ellipsoid "
            "(icosphere topology scaled by (1.5,1.0,0.75)), constant triangular "
            "panels, centroid collocation. The manufactured data is the exact "
            "fluid-domain normal derivative of the Kelvin-transformed solid "
            "harmonic psi_l = h_l/r^(2l+1); the errors are discretisation errors "
            "of the second-kind exterior BEM. No free-surface, wave or ship-hull "
            "physics is included."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi-axes", nargs="+", type=float, default=[1.5, 1.0, 0.75])
    parser.add_argument("--degrees", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--subdivisions", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--json", type=Path, help="also write machine-readable JSON")
    args = parser.parse_args()
    try:
        study = run(args.subdivisions, args.degrees, tuple(args.semi_axes))
    except ValueError as error:
        parser.error(str(error))
    rendered = json.dumps(study, indent=2, sort_keys=True, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
