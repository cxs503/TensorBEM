#!/usr/bin/env python3
"""Run BEM-CYL-FREE-SURFACE-ADDED benchmark (R2, m33234).

A 2-D circular cylinder (radius ``a``) with its centre at depth ``h`` below a
plane free surface, translating with velocity ``U`` parallel to the surface.
The added mass per unit length in the *infinite-frequency* (``phi = 0`` on the
free surface) limit is computed by TensorBEM's 2-D free-surface BEM
(:func:`tensorbem.free_surface_solver.solve_radiation_indirect`, sway mode)
and graded against the corrected classical reference.

Reference correction (see ``verdict.json`` notes)
------------------------------------------------
The reference series written in the round-1 case spec,
``m_a = pi*rho*a^2 * [1 - 2*sum_{n>=1} (a/h)^{2n} * n/(n+1)]``, is **wrong**:
it evaluates to 0.045 at ``h/a = 1.5`` while the true ``phi = 0`` limit is
~0.81.  The error was traced to a factor-2 over-count of the image dipole
(leading term ``-(a/h)^2`` instead of the correct ``-(1/2)(a/h)^2``).  Three
independent routes agree on the corrected value:

* the two-cylinder image model ``self - mutual_transverse``
  (:func:`tensorbem.analytic.two_cylinder_added_mass`, analytic multipole
  series, no BEM);
* an independent image-Green-function BEM (``G = (1/2pi)[log r - log r']``,
  ``phi = 0`` on the free surface);
* the method of fundamental sources
  (:func:`tensorbem.free_surface_solver.radiation_reference`).

The corrected reference used here is the two-cylinder image model
``self - mutual_transverse`` (separation ``2h``), which is the analytic
``phi = 0`` limit for a cylinder translating parallel to a free surface.

Usage:
    PYTHONPATH=src python3 benchmarks/BEM-CYL-FREE-SURFACE-ADDED/run.py \
        --a 1.0 --h_over_a 1.5 2.0 3.0 5.0 --rho 1025 --g 9.80665 --panels 128 \
        --nu 100 --output benchmarks/BEM-CYL-FREE-SURFACE-ADDED/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorbem.analytic import two_cylinder_added_mass
from tensorbem.free_surface_solver import solve_radiation_indirect
from tensorbem.geometry import PanelMesh

# Defaults from the case spec.
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
# Large nu -> the free-surface Green function collapses to the image kernel
# G = (1/2pi)[log r - log r'] (the phi=0 / infinite-frequency limit); the
# residual wave term exp(-nu*depth) is ~1e-44 at nu=100 for these depths.
NU = 100.0
PANELS = 128


def circle_mesh(panel_count: int, radius: float, submergence: float) -> PanelMesh:
    """Equally spaced panels on a full circle centred at ``-submergence``."""
    if panel_count < 8:
        raise ValueError("panel_count must be at least 8")
    angles = 2.0 * math.pi * np.arange(panel_count) / panel_count
    return PanelMesh(
        np.column_stack(
            (radius * np.cos(angles), radius * np.sin(angles) - submergence)
        )
    )


def corrected_reference(radius: float, h_over_a: float, density: float) -> float:
    """Analytic ``phi = 0`` limit: two-cylinder image model ``self - mutual``.

    The real cylinder at ``(0, -h)`` and its ``phi = 0`` image at ``(0, +h)``
    are separated by ``2h``; the cylinder translates parallel to the surface
    (transverse to the line of centres), so the relevant combination is
    ``self_added_mass - mutual_added_mass_transverse``.
    """
    result = two_cylinder_added_mass(radius, 2.0 * h_over_a * radius, density, terms=40)
    return (
        result.self_added_mass - result.mutual_added_mass_transverse
    ) / result.displaced_mass_per_span


def run_benchmark(
    radius: float = RADIUS,
    h_over_a_values: list[float] | None = None,
    density: float = DENSITY,
    gravity: float = GRAVITY,
    nu: float = NU,
    panels: int = PANELS,
) -> dict:
    """Run the benchmark for each ``h/a`` and return the JSON digest."""
    if h_over_a_values is None:
        h_over_a_values = [1.5, 2.0, 3.0, 5.0]
    displaced = density * math.pi * radius * radius
    rows = {}
    for h in h_over_a_values:
        mesh = circle_mesh(panels, radius, h)
        # Sway = horizontal translation parallel to the free surface.
        result = solve_radiation_indirect(mesh, nu, "sway", density=density)
        mu_got = float(np.asarray(result.added_mass).ravel()[0]) / displaced
        mu_ref = corrected_reference(radius, h, density)
        rel_error = abs(mu_got - mu_ref) / abs(mu_ref)
        rows[str(h)] = {
            "h_over_a": h,
            "mu_got": mu_got,
            "mu_ref": mu_ref,
            "rel_error": rel_error,
            "panels": panels,
            "nu": nu,
        }
    return {
        "radius": radius,
        "density": density,
        "gravity": gravity,
        "nu": nu,
        "panels": panels,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEM-CYL-FREE-SURFACE-ADDED")
    parser.add_argument("--a", type=float, default=RADIUS)
    parser.add_argument("--h_over_a", type=float, nargs="+", default=[1.5, 2.0, 3.0, 5.0])
    parser.add_argument("--rho", type=float, default=DENSITY)
    parser.add_argument("--g", type=float, default=GRAVITY)
    parser.add_argument("--nu", type=float, default=NU)
    parser.add_argument("--panels", type=int, default=PANELS)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()

    digest = run_benchmark(
        radius=args.a,
        h_over_a_values=args.h_over_a,
        density=args.rho,
        gravity=args.g,
        nu=args.nu,
        panels=args.panels,
    )
    args.output.write_text(json.dumps(digest, indent=2, allow_nan=False))
    print(json.dumps(digest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
