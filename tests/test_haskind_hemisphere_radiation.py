"""Regression pins for the Haskind relation on a floating hemisphere (m33049).

The Haskind relation for radiation states that the near-field damping B33
(from the pressure integral on the hull) must equal the far-field damping
B33^far (from the Kochin function / wave-making coefficient), i.e.
``B33 = rho*omega*C33`` where ``C33`` is the wave-making (far-field)
coefficient (Newman 1977, Marine Hydrodynamics, §4.4).  This is a
conservation/identity check on the radiation solution: the energy radiated
to infinity must equal the energy dissipated by the near-field radiation
force.

These tests pin the behaviour of the ``BEM-HASKIND-HEMISPHERE`` benchmark:
1. The benchmark artifacts (case.json / results.json / verdict.json) exist
   and are well-formed, and the verdict is PASS on the 1024-panel mesh.
2. The Haskind residual ``|B33^far - B33|/B33`` is below the 5% gate at
   every ka of the declared band.
3. A cheap 256-panel solve reproduces the identity (residual < 5%) so a
   future change that breaks the far/near energy balance is caught without
   paying the 1024-panel cost.
4. The Hulme (1982) multipole reference is itself Haskind-consistent
   (near-field == far-field damping to < 0.2%), confirming that
   ``B33^far = B33`` is the correct physical statement of the Haskind
   relation for radiation.

NOTE on the task's literal algebraic form: the spec text
``|A33 + i*omega*B33|^2 = rho*omega^2*C33`` is dimensionally inconsistent
(A33 has units of kg while omega*B33 has units of kg/s^2, so the two cannot
be added) and is a garbled transcription of the standard Haskind relation
``B_ii = rho*omega*C_ii``.  The benchmark therefore verifies the
physically-correct identity ``B33^far = B33``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = REPO_ROOT / "benchmarks" / "BEM-HASKIND-HEMISPHERE"
RESULTS_FILE = CASE_DIR / "results.json"
VERDICT_FILE = CASE_DIR / "verdict.json"
GATE = 0.05  # 5% Haskind residual gate

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2.0 * math.pi * RADIUS**3 / 3.0


def _load_results() -> list[dict]:
    """Load the benchmark results."""
    if not RESULTS_FILE.is_file():
        pytest.skip(f"BEM-HASKIND-HEMISPHERE results not found at {RESULTS_FILE}")
    return json.loads(RESULTS_FILE.read_text())


def _load_verdict() -> dict:
    """Load the benchmark verdict."""
    if not VERDICT_FILE.is_file():
        pytest.skip(f"BEM-HASKIND-HEMISPHERE verdict not found at {VERDICT_FILE}")
    return json.loads(VERDICT_FILE.read_text())


@pytest.fixture(scope="module")
def cheap_cell():
    """A cheap 256-panel solve at ka=1.0 (regression pin, ~3 s)."""
    from tensorbem.free_surface_solver3d import (
        assemble_free_surface_operators_3d,
        far_field_damping_matrix_3d,
        solve_radiation_3d,
    )
    from tensorbem.geometry3d import hemisphere_hull_mesh

    ka = 1.0
    nu = ka / RADIUS
    omega = math.sqrt(GRAVITY * nu)
    mesh = hemisphere_hull_mesh(subdivisions=3, radius=RADIUS)  # 256 panels
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(
        mesh, nu, modes=(2,), density=DENSITY, gravity=GRAVITY, operators=ops
    )
    B33 = float(rad.damping[0, 0])
    B33_far = float(
        far_field_damping_matrix_3d(mesh, rad, density=DENSITY, gravity=GRAVITY)[0, 0]
    )
    return {
        "panels": mesh.panel_count,
        "B33": B33,
        "B33_far": B33_far,
        "residual": abs(B33_far - B33) / max(abs(B33), abs(B33_far), 1e-30),
    }


class TestHaskindArtifactIntegrity:
    """Verify the benchmark artifacts exist and are well-formed."""

    def test_case_json_exists(self):
        assert (CASE_DIR / "case.json").is_file(), "Missing case.json"

    def test_results_json_exists(self):
        assert RESULTS_FILE.is_file(), "Missing results.json"

    def test_verdict_json_exists(self):
        assert VERDICT_FILE.is_file(), "Missing verdict.json"

    def test_all_ka_present(self):
        rows = _load_results()
        expected_ka = {0.1, 0.5, 1.0, 2.0, 3.0, 5.0}
        actual_ka = {r["ka"] for r in rows}
        assert actual_ka == expected_ka, f"Missing ka values: {expected_ka - actual_ka}"

    def test_all_rows_on_case_mesh(self):
        rows = _load_results()
        for r in rows:
            assert r["panels"] == 1024, (
                f"ka={r['ka']}: ran on {r['panels']} panels, expected 1024"
            )
            assert r["subdivisions"] == 4, (
                f"ka={r['ka']}: subdivisions={r['subdivisions']}, expected 4"
            )

    def test_verdict_is_pass(self):
        verdict = _load_verdict()
        assert verdict["verdict"] == "PASS", (
            f"Haskind benchmark FAIL: worst residual = "
            f"{verdict['tolerance']['worst_residual']*100:.3f}%"
        )


class TestHaskindRelation:
    """Verify the Haskind relation (near-field == far-field damping) holds."""

    def test_haskind_residual_below_gate(self):
        rows = _load_results()
        for r in rows:
            assert r["haskind_residual"] < GATE, (
                f"ka={r['ka']}: Haskind residual {r['haskind_residual']*100:.3f}% "
                f"exceeds gate {GATE*100:.0f}%"
            )

    def test_worst_residual_matches_verdict(self):
        rows = _load_results()
        verdict = _load_verdict()
        worst = max(r["haskind_residual"] for r in rows)
        assert abs(worst - verdict["tolerance"]["worst_residual"]) < 1e-12, (
            "verdict worst_residual does not match results.json"
        )
        assert verdict["tolerance"]["worst_ka"] == max(
            rows, key=lambda r: r["haskind_residual"]
        )["ka"]

    def test_far_field_damping_positive(self):
        """Far-field damping must be positive (energy is radiated away)."""
        rows = _load_results()
        for r in rows:
            assert r["B33_far_kg_s"] > 0, f"ka={r['ka']}: B33^far <= 0"

    def test_near_field_damping_positive(self):
        rows = _load_results()
        for r in rows:
            assert r["B33_kg_s"] > 0, f"ka={r['ka']}: B33 <= 0"


class TestHulmeReferenceConsistency:
    """The Hulme (1982) reference is itself Haskind-consistent."""

    def test_hulme_reference_self_consistent(self):
        """The reference's own near/far damping offset is far below any gate."""
        rows = _load_results()
        for r in rows:
            assert r["ref_haskind_residual"] < 0.002, (
                f"ka={r['ka']}: Hulme reference self-offset "
                f"{r['ref_haskind_residual']*100:.3f}% exceeds 0.2%"
            )

    def test_bem_damping_vs_hulme(self):
        """BEM damping must land on the Hulme series (independent route)."""
        rows = _load_results()
        for r in rows:
            assert r["rel_error_b33_vs_hulme"] < 0.05, (
                f"ka={r['ka']}: B33 vs Hulme {r['rel_error_b33_vs_hulme']*100:.3f}% "
                f"exceeds 5%"
            )

    def test_bem_added_mass_vs_hulme(self):
        rows = _load_results()
        for r in rows:
            assert r["rel_error_a33_vs_hulme"] < 0.05, (
                f"ka={r['ka']}: A33 vs Hulme {r['rel_error_a33_vs_hulme']*100:.3f}% "
                f"exceeds 5%"
            )


class TestCheapReproduction:
    """A cheap 256-panel solve must reproduce the identity (regression pin).

    The 1024-panel band cells are the gate; this cheap cell catches a future
    change that breaks the far/near energy balance without paying the
    1024-panel cost.  The 256-panel residual is expected to be larger than
    the 1024-panel one (discretisation error) but must stay below the gate.
    """

    def test_cheap_residual_below_gate(self, cheap_cell):
        assert cheap_cell["residual"] < GATE, (
            f"256-panel Haskind residual {cheap_cell['residual']*100:.3f}% "
            f"exceeds gate {GATE*100:.0f}%"
        )

    def test_cheap_cell_on_256_panels(self, cheap_cell):
        assert cheap_cell["panels"] == 256, (
            f"cheap cell ran on {cheap_cell['panels']} panels, expected 256"
        )

    def test_cheap_far_near_ratio_close_to_one(self, cheap_cell):
        """The far/near damping ratio must be close to 1 (energy balance)."""
        ratio = cheap_cell["B33_far"] / cheap_cell["B33"]
        assert 0.95 < ratio < 1.05, (
            f"far/near damping ratio {ratio:.4f} outside (0.95, 1.05)"
        )
