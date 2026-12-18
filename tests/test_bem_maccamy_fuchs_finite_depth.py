"""Regression test: BEM-MACCAMY-FUCHS-FINITE-DEPTH case (m33002, R2).

R1 (m32983) FAILed because the case drove the *radiation* solver
``tensorbem.finite_depth_solver3d.solve_radiation_finite_depth_3d`` -- a
closed, fully-submerged-body radiation solver that rejects meshes touching
the free surface or the sea bed -- on a hand-built 3-D triangle mesh of a
surface-piercing bottom-mounted cylinder (``TriangleMesh`` API mismatch).

For a bottom-mounted vertical cylinder of uniform cross-section the
finite-depth diffraction problem separates vertically *exactly* into the 2-D
exterior Helmholtz problem with analytic vertical mode integration
``tanh(k h)/k`` (MacCamy & Fuchs 1955 reduction), which is what
``tensorbem.helmholtz.solve_vertical_cylinder_diffraction`` implements and
which the deep-water case ``BEM-MACCAMY-FUCHS-DIFF`` already validated.

This test drives the case pipeline end-to-end (``run_case``) and requires
agreement with the closed-form finite-depth solution within the declared
5% tolerance.  Before the R2 fix the case module exposed no ``run_case``
entry point and its pipeline raised, so this test fails on the R1 code.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "BEM-MACCAMY-FUCHS-FINITE-DEPTH"
    / "run.py"
)


def _load_case_module():
    spec = importlib.util.spec_from_file_location(
        "maccamy_fuchs_finite_depth_case", CASE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def case_module():
    return _load_case_module()


@pytest.fixture(scope="module")
def case_result(case_module):
    # 128 panels: ~1 s solve, error ~1e-4 -- far inside the 5% gate.
    return case_module.run_case(panels=128)


class TestFiniteDepthMacCamyFuchsCase:
    def test_case_verdict_pass(self, case_result):
        assert case_result["verdict"] == "PASS"

    def test_horizontal_force_within_tolerance(self, case_result):
        assert case_result["rel_error"]["Fx_norm"] <= 0.05

    def test_heave_force_exact_zero(self, case_result):
        # n_z = 0 on the wetted side surface: F_z vanishes exactly.
        assert case_result["ref"]["Fz_norm"] == 0.0
        assert case_result["got"]["Fz_norm"] == 0.0
        assert case_result["rel_error"]["Fz_norm"] == 0.0

    def test_reference_matches_closed_form(self, case_result):
        # MacCamy-Fuchs (1955) finite-depth closed form at ka = 1, h/a = 1:
        # |F_x| / (rho g A a) = 3.2817535578562733 (independent of the BEM).
        assert case_result["ref"]["Fx_norm"] == pytest.approx(
            3.2817535578562733, rel=1.0e-9
        )

    def test_bem_force_magnitude_sane(self, case_result):
        got = case_result["got"]["Fx_norm"]
        ref = case_result["ref"]["Fx_norm"]
        assert 0.5 * ref < got < 1.5 * ref
