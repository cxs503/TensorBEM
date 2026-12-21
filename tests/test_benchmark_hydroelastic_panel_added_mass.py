"""Regression test for benchmark BEM-HYDROELASTIC-PANEL-ADDED-MASS.

Locks the correct closed-form reference A = rho/(2*pi) * I_rect
(= 221.9017102829617 kg for a=1.0 m, b=0.6 m, rho=1025 kg/m3) and requires
the TensorBEM Galerkin panel solver to match it within the benchmark tolerance.

History: m33592 altered this reference by a factor of 2 to rho/pi
(443.8034205659234 kg) and verified an unseeded Monte Carlo script against
it.  This test fails on that tree (wrong case.json reference, no BEM solver
used) and passes after the fix in mission 33680.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from tensorbem.hydroelastic import (
    DryMode,
    ElasticPanel,
    exact_uniform_added_mass,
    panel_added_mass_matrix,
    rectangle_self_integral,
)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "BEM-HYDROELASTIC-PANEL-ADDED-MASS"

REF_A = 221.9017102829617
REF_I_RECT = 1.360243478719928
REF_W11 = 583.5789963964897
REF_W21 = 1047.00937588782
REL_TOL = 0.01


def _panel() -> ElasticPanel:
    return ElasticPanel(
        length=1.0,
        breadth=0.6,
        thickness=0.01,
        young_modulus=210.0e9,
        poisson_ratio=0.3,
        plate_density=7850.0,
        fluid_density=1025.0,
    )


def _independent_rectangle_integral(a: float, b: float) -> float:
    """Independent closed-form-outer / quadrature-inner evaluation of

        I = 4 int_0^a (a-u) int_0^b (b-v)/sqrt(u^2+v^2) dv du

    The inner integral is analytic (asinh / sqrt); the remaining logarithmic
    endpoint singularity at u=0 is removed with u = a s^2.
    """
    from scipy.integrate import quad

    def inner(u: float) -> float:
        return (a - u) * (
            b * math.asinh(b / u) - (math.sqrt(u * u + b * b) - u)
        )

    def integrand(s: float) -> float:
        u = a * s * s
        return inner(u) * (2.0 * a * s)

    val, _err = quad(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)
    return 4.0 * val


def test_case_reference_is_not_doubled():
    case = json.loads((BENCH / "case.json").read_text())
    ref = next(
        item for item in case["ref"] if "added mass" in item["quantity"]
    )
    assert ref["value"] == REF_A
    assert math.isclose(ref["value"] / REF_A, 1.0, rel_tol=1e-12)


def test_closed_form_and_independent_quadrature():
    panel = _panel()
    assert math.isclose(
        rectangle_self_integral(1.0, 0.6), REF_I_RECT, rel_tol=1e-12
    )
    assert math.isclose(exact_uniform_added_mass(panel), REF_A, rel_tol=1e-12)
    quad = _independent_rectangle_integral(1.0, 0.6)
    A_quad = 1025.0 / (2.0 * math.pi) * quad
    assert math.isclose(A_quad, REF_A, rel_tol=1e-9)


def test_dry_modal_frequencies():
    panel = _panel()
    assert math.isclose(DryMode(1, 1, panel).omega_dry, REF_W11, rel_tol=1e-12)
    assert math.isclose(DryMode(2, 1, panel).omega_dry, REF_W21, rel_tol=1e-12)


def test_galerkin_bem_uniform_added_mass_convergence():
    panel = _panel()
    mode = DryMode(1, 1, panel)
    errors = []
    for nx, ny in [(8, 5), (16, 10)]:
        _, kernel = panel_added_mass_matrix(
            panel, [mode], nx=nx, ny=ny, return_kernel=True
        )
        A = panel.fluid_density / (2.0 * math.pi) * float(kernel.sum())
        errors.append(abs(A - REF_A) / REF_A)
    assert errors[0] < REL_TOL
    assert errors[1] < REL_TOL
    # convergence: refining 8x5 -> 16x10 lowers the error
    assert errors[1] < errors[0]


def test_benchmark_script_passes_and_is_deterministic():
    tmp = BENCH / ".pytest_tmp_results.json"
    tmp_v = BENCH / ".pytest_tmp_verdict.json"
    try:
        runs = []
        for _ in range(2):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(BENCH / "run.py"),
                    "--levels",
                    "8x5,16x10",
                    "--json",
                    str(tmp),
                    "--verdict",
                    str(tmp_v),
                ],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            runs.append(json.loads(tmp.read_text()))
        assert runs[0] == runs[1]
        res = runs[0]
        assert res["verdict"] == "PASS"
        assert math.isclose(
            res["closed_form"]["ref_uniform_added_mass_kg"], REF_A, rel_tol=1e-12
        )
        assert res["worst_added_mass_rel_error_checked_levels"] < REL_TOL
        assert res["worst_omega_rel_error"] < REL_TOL
        assert "TensorBEM" in res["solver"]
    finally:
        for p in (tmp, tmp_v):
            if p.exists():
                p.unlink()


def test_verdict_file_records_correct_reference():
    verdict = json.loads((BENCH / "verdict.json").read_text())
    assert verdict["verdict"] == "PASS"
    assert verdict["ref"]["uniform_added_mass_kg"] == REF_A
    assert verdict["worst_checked_rel_error"] < REL_TOL
    # mission_id must match the MISSION_ID declared by the generating script
    # (the benchmark has been relayed across missions; do not pin one id).
    import re
    run_src = (BENCH / "run.py").read_text()
    m = re.search(r"^MISSION_ID\s*=\s*(\d+)", run_src, flags=re.M)
    assert m is not None
    assert verdict["mission_id"] == int(m.group(1))
