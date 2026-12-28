#!/usr/bin/env python3
"""Discrete-geometry audit for the 64-panel translating-cylinder added mass.

The workload mesh is an *inscribed* regular 64-gon, whose exact added mass is
below ``rho*pi*a^2``.  This audit separates the two error sources:

1. keep the same 64-gon geometry and subdivide every edge into ``k`` sub-panels.
   As ``k`` grows the BEM discretisation error shrinks while the geometry stays
   the 64-gon, so the sequence converges to the exact added mass of that
   polygon;
2. compare that limit with ``run.inscribed_polygon_added_mass`` (Schwarz-
   Christoffel conformal radius, ``m = rho*pi*c**2``).

Writes ``geometry_audit.json`` next to this file.

Usage::

    PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/geometry_audit.py
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

from tensorbem.geometry import PanelMesh, regular_polygon  # noqa: E402
from tensorbem.solver import compute_added_mass_matrix_2d  # noqa: E402


def _load_run_module():
    spec = importlib.util.spec_from_file_location("cylinder_added_mass_run", HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def subdivided_polygon(vertices: np.ndarray, subdivisions: int) -> PanelMesh:
    """Subdivide each edge of a closed polygon into ``subdivisions`` panels."""
    points: list[np.ndarray] = []
    count = len(vertices)
    for index in range(count):
        start = vertices[index]
        end = vertices[(index + 1) % count]
        for step in range(subdivisions):
            points.append(start + (end - start) * (step / subdivisions))
    return PanelMesh(np.asarray(points))


def run_audit(
    panels: int = 64,
    subdivisions: tuple[int, ...] = (1, 2, 3, 5, 7),
    radius: float = 1.0,
    density: float = 1025.0,
) -> dict[str, object]:
    run_module = _load_run_module()
    vertices = regular_polygon(panels, radius).vertices
    reference = run_module.closed_form_added_mass(radius, density)
    polygon_reference = run_module.inscribed_polygon_added_mass(panels, radius, density)
    rows = []
    for k in subdivisions:
        mesh = subdivided_polygon(vertices, k)
        solved = compute_added_mass_matrix_2d(mesh, density=density)
        value = float(solved.added_mass_matrix[0, 0])
        rows.append(
            {
                "subdivisions": k,
                "panels": mesh.panel_count,
                "added_mass_per_unit_span": value,
                "relative_error_vs_closed_form": abs(value - reference) / reference,
                "relative_error_vs_inscribed_polygon": abs(value - polygon_reference)
                / polygon_reference,
            }
        )
    return {
        "panels": panels,
        "radius": radius,
        "density": density,
        "closed_form_added_mass_per_unit_span": reference,
        "inscribed_polygon_added_mass_per_unit_span": polygon_reference,
        "inscribed_polygon_relative_deficit_vs_closed_form": abs(
            polygon_reference - reference
        )
        / reference,
        "edge_subdivision_sequence": rows,
    }


def main() -> None:
    document = run_audit()
    target = HERE / "geometry_audit.json"
    target.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(document, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
