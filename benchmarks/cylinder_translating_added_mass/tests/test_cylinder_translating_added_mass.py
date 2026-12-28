"""Tests for the translating-cylinder added-mass workload (64 panels).

The workload lives in ``benchmarks/cylinder_translating_added_mass/run.py`` and
is loaded through ``run.py``'s own path so the tests exercise the shipped entry
point, not a copy of its logic.  Every assertion here is on a physical
invariant or on the declared closed-form criterion, never on a stored number.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

WORKLOAD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKLOAD_DIR.parents[1]
RUN_PATH = WORKLOAD_DIR / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("cylinder_added_mass_run", RUN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_module = _load_run_module()

RADIUS = 1.0
DENSITY = 1025.0


@pytest.fixture(scope="module")
def primary():
    return run_module.solve_added_mass_2d(panels=64, radius=RADIUS, density=DENSITY)


def test_closed_form_is_computed_from_formula():
    expected = DENSITY * math.pi * RADIUS**2
    assert run_module.closed_form_added_mass(RADIUS, DENSITY) == expected
    # The formula scales as rho * a^2, not with any stored constant.
    assert run_module.closed_form_added_mass(2.5 * RADIUS, 3.0 * DENSITY) == pytest.approx(
        3.0 * 2.5**2 * expected, rel=1e-14
    )


def test_64_panel_added_mass_meets_closed_form_criterion(primary):
    reference = run_module.closed_form_added_mass(RADIUS, DENSITY)
    assert reference == pytest.approx(3220.132469929538, rel=1e-14)
    assert primary["panels"] == 64
    assert primary["closed_form_added_mass_per_unit_span"] == reference
    assert primary["relative_error"] <= 0.01, primary["relative_error"]
    # Tighter than the criterion, documented so a regression is visible early.
    assert primary["relative_error"] < 1.0e-4, primary["relative_error"]


def test_solver_diagnostics_and_symmetry(primary):
    matrix = np.asarray(primary["added_mass_matrix"], dtype=float)
    assert matrix.shape == (3, 3)
    # Rotational invariance: the two translation modes agree.
    assert matrix[0, 0] == pytest.approx(matrix[1, 1], rel=1e-12)
    assert matrix[0, 1] == pytest.approx(0.0, abs=1e-10 * matrix[0, 0])
    assert matrix[1, 0] == pytest.approx(0.0, abs=1e-10 * matrix[0, 0])
    # A circle has zero added moment of inertia (Lamb: (1/8) rho pi (a^2 - b^2)^2).
    assert matrix[2, 2] == pytest.approx(0.0, abs=1e-9 * matrix[0, 0])
    assert primary["symmetry_error"] <= 1e-12 * primary["added_mass_per_unit_span"]
    assert primary["max_relative_residual_l2"] < 1e-10
    assert primary["condition_number"] < 10.0
    # Inscribed polygon: area is below the circle, perimeter too.
    assert 0.99 < primary["area_ratio"] < 1.0
    assert primary["perimeter"] < 2.0 * math.pi * RADIUS


def test_density_linearity():
    light = run_module.solve_added_mass_2d(panels=64, radius=RADIUS, density=DENSITY)
    heavy = run_module.solve_added_mass_2d(panels=64, radius=RADIUS, density=2.0 * DENSITY)
    assert heavy["added_mass_per_unit_span"] == pytest.approx(
        2.0 * light["added_mass_per_unit_span"], rel=1e-12
    )
    assert heavy["relative_error"] == pytest.approx(light["relative_error"], abs=1e-14)


def test_radius_squared_scaling():
    base = run_module.solve_added_mass_2d(panels=64, radius=RADIUS, density=DENSITY)
    doubled = run_module.solve_added_mass_2d(panels=64, radius=3.0 * RADIUS, density=DENSITY)
    assert doubled["added_mass_per_unit_span"] == pytest.approx(
        9.0 * base["added_mass_per_unit_span"], rel=1e-10
    )
    assert doubled["relative_error"] == pytest.approx(base["relative_error"], rel=1e-6)


def test_motion_axis_x_and_y_agree(primary):
    other = run_module.solve_added_mass_2d(
        panels=64, radius=RADIUS, density=DENSITY, motion_axis="y"
    )
    assert other["added_mass_per_unit_span"] == pytest.approx(
        primary["added_mass_per_unit_span"], rel=1e-12
    )


def test_result_is_deterministic(primary):
    again = run_module.solve_added_mass_2d(panels=64, radius=RADIUS, density=DENSITY)
    assert again["added_mass_per_unit_span"] == primary["added_mass_per_unit_span"]


def test_convergence_error_decreases_with_panel_count():
    panels = (32, 64, 128)
    errors = [
        run_module.solve_added_mass_2d(panels=n, radius=RADIUS, density=DENSITY)["relative_error"]
        for n in panels
    ]
    assert errors[0] > errors[1] > errors[2] > 0.0
    order = math.log(errors[0] / errors[1]) / math.log(panels[1] / panels[0])
    assert order > 2.0, order


def test_inscribed_polygon_reference_is_consistent(primary):
    polygon_reference = run_module.inscribed_polygon_added_mass(64, RADIUS, DENSITY)
    circle_reference = run_module.closed_form_added_mass(RADIUS, DENSITY)
    # The inscribed polygon is smaller than the circle: its exact added mass is
    # strictly below the closed form, by an O(1/n^2) chord deficit.
    assert 0.99 < polygon_reference / circle_reference < 1.0
    rounded = run_module.inscribed_polygon_added_mass(128, RADIUS, DENSITY)
    deficit_64 = 1.0 - polygon_reference / circle_reference
    deficit_128 = 1.0 - rounded / circle_reference
    assert deficit_64 / deficit_128 == pytest.approx(4.0, rel=0.05)
    # The panel solve stays within 1 % of the discrete polygon too, so the
    # headline number is not an artefact of the geometry convention.
    gap = abs(primary["added_mass_per_unit_span"] - polygon_reference) / polygon_reference
    assert gap <= 0.01, gap


def test_crosscheck_with_dirichlet_energy_formulation(primary):
    check = run_module.ellipse_added_mass_run(64, RADIUS, RADIUS, 1.0, DENSITY, "x")
    assert check["added_mass_relative_error"] <= 0.01, check["added_mass_relative_error"]
    gap = abs(check["added_mass_per_unit_span"] - primary["added_mass_per_unit_span"]) / abs(
        primary["added_mass_per_unit_span"]
    )
    assert gap <= 0.01, gap


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        run_module.solve_added_mass_2d(panels=2)
    with pytest.raises(ValueError):
        run_module.solve_added_mass_2d(panels=64, radius=0.0)
    with pytest.raises(ValueError):
        run_module.solve_added_mass_2d(panels=64, density=-1.0)
    with pytest.raises(ValueError):
        run_module.solve_added_mass_2d(panels=64, motion_axis="z")
    with pytest.raises(ValueError):
        run_module.run_workload(panels=64, tolerance=-0.5)
    with pytest.raises(ValueError):
        run_module.run_workload(panels=64, convergence_panels=())
    with pytest.raises(ValueError):
        run_module.closed_form_added_mass(radius=float("nan"))


def test_cli_writes_machine_readable_result(tmp_path):
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(RUN_PATH),
            "--panels",
            "32",
            "--convergence-panels",
            "16",
            "32",
            "--no-crosscheck",
            "--output",
            str(output),
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["workload"] == "cylinder-translating-added-mass-64"
    assert document["params"]["panels"] == 32
    assert [row["panels"] for row in document["convergence"]] == [16, 32]
    assert document["verdict"]["status"] == "PASS"
    assert document["reference"]["formula"] == "rho * pi * a^2"
    assert document["reference"]["added_mass_per_unit_span"] == pytest.approx(
        DENSITY * math.pi * RADIUS**2, rel=1e-14
    )


def test_checked_in_artifacts_match_a_fresh_solve(primary):
    result = json.loads((WORKLOAD_DIR / "result.json").read_text(encoding="utf-8"))
    verdict = json.loads((WORKLOAD_DIR / "verdict.json").read_text(encoding="utf-8"))
    assert result["verdict"]["status"] == "PASS"
    assert verdict["verdict"] == "PASS"
    assert result["primary"]["added_mass_per_unit_span"] == pytest.approx(
        primary["added_mass_per_unit_span"], rel=1e-13
    )
    assert verdict["got"]["added_mass_per_unit_span"] == pytest.approx(
        primary["added_mass_per_unit_span"], rel=1e-13
    )
    assert verdict["ref"]["added_mass_per_unit_span"] == pytest.approx(
        DENSITY * math.pi * RADIUS**2, rel=1e-13
    )
    assert [row["panels"] for row in result["convergence"]] == [32, 64, 128, 256]
    assert result["params"]["tolerance"] == 0.01
