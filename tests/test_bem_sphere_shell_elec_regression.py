"""Regression tests for BENCH-BEM-SPHERE-SHELL-ELEC (m30338 FAIL -> m30402 fix).

The m30338 round failed at the 2048-tri target mesh (1280 panels/surface):
the icosphere's *flat* triangular panels lie inside the sphere, displacing
the surface by the triangle sagitta (an ``O(h**2)`` geometric error).  The
mid-gap potential is a difference of two ``O(1)`` single-layer
contributions (``+1.333`` from the inner sphere, ``-1.0`` from the outer
shell), so the per-surface faceting error is amplified to 1.35% relative
error against the 1% tolerance.

The m30402 fix assembles the single-layer operator on exact *spherical*
(curved) panels: the flat-panel quadrature is radially projected onto the
sphere with the exact area Jacobian ``R**2 d/|q|**3``
(:mod:`tensorbem.spherical_panels3d`).  With the exact geometry the BEM
recovers the textbook closed form to the quadrature floor (~1e-8 relative)
at every mesh level.

These tests pin the regression:

* the projected quadrature places points on the sphere and integrates
  constants exactly (per-panel spherical area);
* the assembled single-layer matrix satisfies the closed-surface invariant
  (row sums = interior potential of a unit density = ``R`` for a sphere);
* end-to-end, the benchmark at 320 panels/surface (subdivision 2, a
  fraction of the target budget) is within 1% of the closed form -- with
  flat panels the same mesh gives 5.35% (negative control below).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tensorbem.geometry3d import icosphere
from tensorbem.spherical_panels3d import (
    assemble_single_layer_spherical,
    integrate_single_layer_spherical_self_batch,
    spherical_panel_centroids,
    spherical_panel_quadrature,
)

_BENCHMARK_RUN = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "BEM-SPHERE-SHELL-ELEC" / "run.py"
)


def _spherical_triangle_areas(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, radius: float
) -> np.ndarray:
    """Exact spherical-triangle areas via the spherical excess (independent
    of any quadrature): ``A = R**2 (alpha + beta + gamma - pi)`` with the
    interior angles from the tangent vectors at each vertex."""

    def _angle(at: np.ndarray, to: np.ndarray, other: np.ndarray) -> np.ndarray:
        at = at / np.linalg.norm(at, axis=1, keepdims=True)
        t1 = to - np.einsum("ij,ij->i", to, at)[:, None] * at
        t2 = other - np.einsum("ij,ij->i", other, at)[:, None] * at
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 /= np.linalg.norm(t2, axis=1, keepdims=True)
        return np.arccos(np.clip(np.einsum("ij,ij->i", t1, t2), -1.0, 1.0))

    alpha = _angle(v0, v1, v2)
    beta = _angle(v1, v2, v0)
    gamma = _angle(v2, v0, v1)
    return radius**2 * (alpha + beta + gamma - math.pi)


def test_projected_quadrature_points_on_sphere_and_area_exact() -> None:
    """Projected points lie on the sphere; weight sums are the spherical areas."""
    radius = 1.37  # non-unit radius: no hidden assumption about R = 1
    mesh = icosphere(2, radius=radius)
    faces = mesh.vertices[mesh.faces]
    v0, v1, v2 = faces[:, 0], faces[:, 1], faces[:, 2]

    points, weights = spherical_panel_quadrature(v0, v1, v2, radius, order=8)

    # every quadrature point is on the sphere
    assert np.abs(np.linalg.norm(points, axis=2) - radius).max() <= 1e-12 * radius

    # per-panel weight sum == exact spherical-triangle area
    areas = weights.sum(axis=1)
    exact = _spherical_triangle_areas(v0, v1, v2, radius)
    assert np.abs(areas - exact).max() <= 1e-10 * exact.max()

    # total area == 4 pi R^2 (the rule integrates constants exactly)
    assert abs(areas.sum() - 4.0 * math.pi * radius**2) <= 1e-10 * radius**2

    # collocation points are on the sphere too
    centroids = spherical_panel_centroids(v0, v1, v2, radius)
    assert np.abs(np.linalg.norm(centroids, axis=1) - radius).max() <= 1e-12 * radius


def test_self_integral_matches_row_sum_invariant() -> None:
    """Polar-sector self integral + projected Duffy off-diagonal must give a
    single-layer matrix whose row sums equal the interior potential of a
    unit density, which is exactly ``R`` for a sphere."""
    radius = 1.0
    mesh = icosphere(2, radius=radius)
    single = assemble_single_layer_spherical(mesh, radius)
    row_sums = single.sum(axis=1)
    assert np.abs(row_sums - radius).max() <= 1e-5 * radius


def test_self_integral_converges_in_both_directions() -> None:
    """The self integral is smooth in both polar directions after the
    removable-singularity treatment: refining either direction changes the
    result only at round-off level."""
    radius = 1.37
    mesh = icosphere(2, radius=radius)
    faces = mesh.vertices[mesh.faces]
    base = integrate_single_layer_spherical_self_batch(
        faces, radius, order=64, rho_order=16
    )
    for kwargs in (
        {"order": 128, "rho_order": 16},
        {"order": 64, "rho_order": 32},
        {"order": 32, "rho_order": 8},
    ):
        refined = integrate_single_layer_spherical_self_batch(faces, radius, **kwargs)
        assert np.abs(refined - base).max() <= 1e-10 * base.max()


def _run_benchmark(tmp_path: Path, extra: list[str]) -> dict:
    out = tmp_path / "results.json"
    completed = subprocess.run(
        [sys.executable, str(_BENCHMARK_RUN), "--a", "1.0", "--b", "2.0",
         "--V0", "1.0", "--panels", "320", "--json", str(out), *extra],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, (
        f"benchmark driver failed:\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}"
    )
    return json.loads(out.read_text())


def test_sphere_shell_mid_gap_within_tolerance_spherical(tmp_path: Path) -> None:
    """Regression (m30338): at 320 panels/surface the mid-gap potential,
    capacitance and inner-surface field must all be within 1% of the
    textbook closed form.  With the legacy flat panels the same mesh gives
    a 5.35% mid-gap error; with spherical panels it is at the quadrature
    floor (~1e-8)."""
    record = _run_benchmark(tmp_path, [])
    assert record["verdict"] == "PASS"
    level = record["levels"][0]
    assert level["panel_geometry"] == "spherical"
    for quantity in ("V_mid", "C", "E_r_a"):
        assert level["rel_error"][quantity] < 0.01, (
            f"{quantity} rel error {level['rel_error'][quantity]:.3e} >= 1%"
        )


def test_flat_panels_still_show_faceting_error(tmp_path: Path) -> None:
    """Negative control: the legacy flat-panel path must still exhibit the
    O(h**2) faceting error at 320 panels/surface (m30338 measured 5.35%),
    so the regression test above genuinely discriminates the fix."""
    record = _run_benchmark(tmp_path, ["--panel-geometry", "flat"])
    level = record["levels"][0]
    assert level["panel_geometry"] == "flat"
    v_mid_error = level["rel_error"]["V_mid"]
    assert 0.03 < v_mid_error < 0.15, (
        f"flat-panel V_mid rel error {v_mid_error:.3e} outside the expected "
        "faceting-error band (3%, 15%)"
    )
