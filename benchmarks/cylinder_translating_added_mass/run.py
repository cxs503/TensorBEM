#!/usr/bin/env python3
"""Workload: added mass of a translating circular cylinder (2-D, 64 panels).

Physics
-------
A circular cylinder of radius ``a`` in an unbounded, inviscid, incompressible
fluid of density ``rho`` translates with unit velocity perpendicular to its
axis.  The added mass per unit span is the classical closed form

    m_a = rho * pi * a ** 2                     [kg/m]

(Lamb, Hydrodynamics, 6th ed., Sec. 6.10), which for a = 1 m and
rho = 1025 kg/m^3 equals 3220.132469929538 kg/m.  The value is *computed* from
the formula at run time (``closed_form_added_mass``); no constant is stored.

Discretisation and solver (all reused from the package, nothing re-implemented)
------------------------------------------------------------------------------
* Geometry: ``tensorbem.geometry.regular_polygon(panels, radius)`` -- a
  counter-clockwise inscribed regular ``panels``-gon.
* Exterior Neumann BEM: ``tensorbem.solver.compute_added_mass_matrix_2d(mesh,
  density)`` assembles the 2-D single-layer (S) and double-layer (H) matrices
  and solves ``(1/2 I - H) phi_j = S (-n_j)`` for the rigid-body mode normals
  ``n_j`` (surge, heave, roll); the added-mass matrix is
  ``A_ij = -rho * integral(phi_j n_i ds)``.
* Cross-check (second formulation, same mesh family): the exterior Dirichlet
  energy integral of ``tensorbem.benchmarks.ellipse_added_mass.run`` evaluated
  at ``semi_major = semi_minor = radius`` (the circle limit), which uses the
  exact trace ``phi = -U * x`` and the computed flux.

Criterion
---------
Relative error of the 64-panel added mass against ``rho * pi * a ** 2`` must be
``<= 1 %`` (``--tolerance``).  The convergence table (32 / 64 / 128 / 256
panels) is always reported so a failing run documents its discretisation error
order.

Note on the discrete geometry
-----------------------------
The 64-panel mesh is an *inscribed* polygon, whose own exact added mass is
slightly below ``rho * pi * a ** 2``.  ``inscribed_polygon_added_mass``
computes that discrete reference from the Schwarz-Christoffel conformal radius
``m = rho * pi * c ** 2`` (the n-gon has zero first-order moment term because
of its n-fold symmetry).  It is reported as an informational diagnostic so the
gap between panel-discretisation error and geometric chord error is visible;
the grading reference stays the closed-form circle value.

Reproduce::

    PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/run.py \
        --output benchmarks/cylinder_translating_added_mass/result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorbem.benchmarks.ellipse_added_mass import run as ellipse_added_mass_run  # noqa: E402
from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.solver import compute_added_mass_matrix_2d  # noqa: E402

DEFAULT_PANELS = 64
DEFAULT_CONVERGENCE_PANELS = (32, 64, 128, 256)
DEFAULT_RADIUS = 1.0
DEFAULT_DENSITY = 1025.0
DEFAULT_TOLERANCE = 0.01
WORKLOAD_ID = "cylinder-translating-added-mass-64"


def closed_form_added_mass(radius: float = DEFAULT_RADIUS, density: float = DEFAULT_DENSITY) -> float:
    """Closed-form added mass per unit span of a circular cylinder, ``rho*pi*a^2``."""
    radius = _positive_finite("radius", radius)
    density = _positive_finite("density", density)
    return density * math.pi * radius**2


def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _validate_panels(panels: int) -> int:
    if isinstance(panels, bool) or int(panels) != panels or int(panels) < 3:
        raise ValueError("panels must be an integer >= 3")
    return int(panels)


def inscribed_polygon_added_mass(
    panels: int, radius: float = DEFAULT_RADIUS, density: float = DEFAULT_DENSITY
) -> float:
    """Exact added mass per unit span of the inscribed regular ``panels``-gon.

    For a regular n-gon the exterior conformal map is

        z = F(zeta) = c * integral (1 - zeta**-n)**(2/n) d(zeta),

    whose Laurent expansion has no ``zeta**-1`` term for n >= 3, so the
    translational added mass is isotropic and equals ``rho * pi * c ** 2``
    with ``c`` the conformal radius.  The vertex radius is
    ``a = c * (1 - J)`` where ``J = integral_1^inf [(1 - t**-n)**(2/n) - 1] dt``,
    which is evaluated here by Gauss-Legendre quadrature after the substitution
    ``t = 1 + s**n`` (smooth integrand, plus the analytic tail beyond t = 4).
    """
    panels = _validate_panels(panels)
    radius = _positive_finite("radius", radius)
    density = _positive_finite("density", density)
    t_end = 4.0
    s_end = (t_end - 1.0) ** (1.0 / panels)
    nodes, weights = np.polynomial.legendre.leggauss(256)
    s = 0.5 * s_end * (nodes + 1.0)
    w = 0.5 * s_end * weights
    t = 1.0 + s**panels
    with np.errstate(divide="ignore"):
        exponent = (2.0 / panels) * np.log1p(-(t ** (-panels)))
    exponent = np.where(np.isfinite(exponent), exponent, -np.inf)
    integrand = np.expm1(exponent)
    j_quad = float(np.sum(w * integrand * panels * s ** (panels - 1)))
    j_tail = -(2.0 / panels) / (panels - 1.0) * t_end ** (-(panels - 1))
    conformal_radius = radius / (1.0 - (j_quad + j_tail))
    return density * math.pi * conformal_radius**2


def solve_added_mass_2d(
    panels: int = DEFAULT_PANELS,
    radius: float = DEFAULT_RADIUS,
    density: float = DEFAULT_DENSITY,
    motion_axis: str = "x",
) -> dict[str, float | int | str | list[list[float]]]:
    """Solve the exterior Neumann added-mass problem on the ``panels``-gon mesh."""
    panels = _validate_panels(panels)
    radius = _positive_finite("radius", radius)
    density = _positive_finite("density", density)
    if motion_axis not in ("x", "y"):
        raise ValueError("motion_axis must be 'x' or 'y'")

    mesh = regular_polygon(panels, radius)
    solved = compute_added_mass_matrix_2d(mesh, density=density)
    matrix = np.asarray(solved.added_mass_matrix, dtype=float)
    index = 0 if motion_axis == "x" else 1
    added_mass = float(matrix[index, index])
    reference = closed_form_added_mass(radius, density)
    exact_area = math.pi * radius**2

    return {
        "panels": mesh.panel_count,
        "radius": radius,
        "density": density,
        "motion_axis": motion_axis,
        "added_mass_per_unit_span": added_mass,
        "closed_form_added_mass_per_unit_span": reference,
        "relative_error": abs(added_mass - reference) / reference,
        "added_mass_matrix": matrix.tolist(),
        "diagonal_ratio_yy_over_xx": float(matrix[1, 1] / matrix[0, 0]),
        "off_diagonal_max_abs": float(max(abs(matrix[0, 1]), abs(matrix[1, 0]))),
        "symmetry_error": float(solved.symmetry_error),
        "condition_number": float(solved.condition_number),
        "max_relative_residual_l2": float(solved.max_relative_residual_l2),
        "polygon_area": float(mesh.area),
        "exact_circle_area": exact_area,
        "area_ratio": float(mesh.area) / exact_area,
        "perimeter": float(mesh.perimeter),
    }


def run_workload(
    panels: int = DEFAULT_PANELS,
    convergence_panels: tuple[int, ...] = DEFAULT_CONVERGENCE_PANELS,
    radius: float = DEFAULT_RADIUS,
    density: float = DEFAULT_DENSITY,
    tolerance: float = DEFAULT_TOLERANCE,
    crosscheck: bool = True,
) -> dict[str, object]:
    """Run the full workload: primary 64-panel result, convergence table, verdict."""
    panels = _validate_panels(panels)
    radius = _positive_finite("radius", radius)
    density = _positive_finite("density", density)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a non-negative finite number")
    convergence_panels = tuple(_validate_panels(n) for n in convergence_panels)
    if not convergence_panels:
        raise ValueError("convergence_panels must not be empty")

    started = time.perf_counter()
    reference = closed_form_added_mass(radius, density)
    primary = solve_added_mass_2d(panels, radius, density, "x")
    primary_y = solve_added_mass_2d(panels, radius, density, "y")

    table: list[dict[str, float | int]] = []
    for count in convergence_panels:
        row = solve_added_mass_2d(count, radius, density, "x")
        discrete_reference = inscribed_polygon_added_mass(count, radius, density)
        table.append(
            {
                "panels": count,
                "added_mass_per_unit_span": row["added_mass_per_unit_span"],
                "relative_error": row["relative_error"],
                "inscribed_polygon_reference": discrete_reference,
                "error_vs_inscribed_polygon": abs(
                    row["added_mass_per_unit_span"] - discrete_reference
                )
                / discrete_reference,
                "condition_number": row["condition_number"],
                "max_relative_residual_l2": row["max_relative_residual_l2"],
            }
        )

    finite_errors = [row["relative_error"] for row in table if row["relative_error"] > 0.0]
    order = None
    if len(finite_errors) >= 2:
        order = float(math.log(finite_errors[0] / finite_errors[1]) / math.log(table[1]["panels"] / table[0]["panels"]))

    result: dict[str, object] = {
        "workload": WORKLOAD_ID,
        "physics": (
            "2-D circular cylinder of radius a translating perpendicular to its "
            "axis in an unbounded, inviscid, incompressible fluid; added mass "
            "per unit span"
        ),
        "reference": {
            "formula": "rho * pi * a^2",
            "source": "Lamb, Hydrodynamics, 6th ed., Sec. 6.10",
            "added_mass_per_unit_span": reference,
        },
        "params": {
            "panels": panels,
            "radius": radius,
            "density": density,
            "tolerance": tolerance,
            "convergence_panels": list(convergence_panels),
            "geometry": "inscribed regular polygon (tensorbem.geometry.regular_polygon)",
            "solver": "tensorbem.solver.compute_added_mass_matrix_2d",
        },
        "primary": primary,
        "symmetry": {
            "x_minus_y_relative": abs(
                primary_y["added_mass_per_unit_span"] - primary["added_mass_per_unit_span"]
            )
            / primary["added_mass_per_unit_span"],
            "added_mass_y": primary_y["added_mass_per_unit_span"],
        },
        "convergence": table,
        "observed_error_order": order,
        "discrete_geometry_reference": {
            "purpose": (
                "informational: exact added mass of the inscribed polygon itself, "
                "not the grading reference"
            ),
            "panels": panels,
            "inscribed_polygon_added_mass_per_unit_span": inscribed_polygon_added_mass(
                panels, radius, density
            ),
            "relative_error_vs_closed_form": abs(
                inscribed_polygon_added_mass(panels, radius, density) - reference
            )
            / reference,
        },
    }

    if crosscheck:
        check = ellipse_added_mass_run(panels, radius, radius, 1.0, density, "x")
        result["crosscheck_dirichlet_energy"] = {
            "source": "tensorbem.benchmarks.ellipse_added_mass.run(semi_major=radius, semi_minor=radius)",
            "panels": panels,
            "added_mass_per_unit_span": check["added_mass_per_unit_span"],
            "relative_error_vs_closed_form": check["added_mass_relative_error"],
            "relative_gap_vs_primary": abs(
                check["added_mass_per_unit_span"] - primary["added_mass_per_unit_span"]
            )
            / primary["added_mass_per_unit_span"],
        }

    passed = bool(primary["relative_error"] <= tolerance)
    result["verdict"] = {
        "criterion": f"relative_error <= {tolerance}",
        "relative_error": primary["relative_error"],
        "pass": passed,
        "status": "PASS" if passed else "FAIL",
    }
    result["runtime_seconds"] = time.perf_counter() - started
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panels", type=int, default=DEFAULT_PANELS)
    parser.add_argument(
        "--convergence-panels",
        type=int,
        nargs="*",
        default=list(DEFAULT_CONVERGENCE_PANELS),
    )
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--no-crosscheck", action="store_true")
    parser.add_argument("--output", type=Path, help="also write machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        result = run_workload(
            panels=args.panels,
            convergence_panels=tuple(args.convergence_panels),
            radius=args.radius,
            density=args.density,
            tolerance=args.tolerance,
            crosscheck=not args.no_crosscheck,
        )
    except ValueError as error:
        parser.error(str(error))
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
