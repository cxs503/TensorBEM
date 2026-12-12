"""Guard for the BEM-WAVE-FLUME-TRANSFER benchmark case.

The case verifies the TensorBEM finite-depth BEM wavemaker solve against the
Biesel-Havelock closed form for a piston wavemaker in a constant-depth flume,
over ``omega = 1..5 rad/s``.

These tests pin three things:

1. the *reference* itself -- four independent routes (library closed form,
   independent closed form + independent dispersion bisection, library
   dispersion + independent closed form, and the full eigenfunction field with
   evanescent modes) must agree to machine precision, so a transcription slip
   in the closed form cannot hide behind an equally wrong BEM number;
2. the *solver* -- the BEM transfer function must match the closed form far
   inside the anchor tolerance (5 %), at every frequency;
3. the *audited finding* -- the anchor design sheet's three numbers are not the
   Biesel-Havelock transfer function: they are that sheet's own locator
   expression evaluated with the deep-water wavenumber ``k = omega^2 / g``.  The
   provenance is pinned here so the correction cannot be silently reverted.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from tensorbem.finite_depth import finite_depth_wavenumber
from tensorbem.wavemaker import exact_elevation, solve_wavemaker, transfer_function

REPO_ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = REPO_ROOT / "benchmarks" / "BEM-WAVE-FLUME-TRANSFER"


def _load_reference_module():
    spec = importlib.util.spec_from_file_location(
        "bem_wave_flume_transfer_reference", CASE_DIR / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


reference = _load_reference_module()

OMEGAS = (1.0, 2.0, 3.0, 4.0, 5.0)
DEPTH = 1.0
G = 9.80665
ANCHOR_TOLERANCE = 0.05
ANCHOR_VALUES = {1.0: 0.001844, 3.0: 0.064896, 5.0: 0.030125}


@pytest.fixture(scope="module")
def case():
    return json.loads((CASE_DIR / "case.json").read_text())


@pytest.mark.parametrize("omega", OMEGAS)
def test_reference_routes_agree(omega: float) -> None:
    """Four independent routes to H/S must agree to <= 1e-12."""
    k_lib = finite_depth_wavenumber(omega * omega / G, DEPTH)
    route_a = transfer_function("piston", k_lib * DEPTH)
    route_b = reference.biesel_piston(reference.dispersion_k(omega, DEPTH, G) * DEPTH)
    route_c = reference.biesel_piston(k_lib * DEPTH)
    wavelength = 2.0 * math.pi / k_lib
    eta = exact_elevation(
        "piston", [8.0 * wavelength], kh=k_lib * DEPTH, depth=DEPTH, stroke=1.0, modes=20
    )[0]
    route_d = 2.0 * abs(eta)
    values = [route_a, route_b, route_c, route_d]
    assert max(values) - min(values) <= 1e-12


@pytest.mark.parametrize("omega", OMEGAS)
def test_bem_matches_closed_form(omega: float) -> None:
    """The BEM transfer function must match the closed form well inside 5 %."""
    kh = reference.dispersion_k(omega, DEPTH, G) * DEPTH
    result = solve_wavemaker("piston", kh=kh, depth=DEPTH, panels=16, stroke=1.0)
    closed = reference.biesel_piston(kh)
    assert abs(result.transfer_bem - closed) / closed <= 1e-6
    assert result.relative_error <= ANCHOR_TOLERANCE


@pytest.mark.parametrize("omega", OMEGAS)
def test_mesh_refinement_is_invariant(omega: float) -> None:
    """8 -> 64 panels must not move the transfer function (vertical wall operator)."""
    kh = reference.dispersion_k(omega, DEPTH, G) * DEPTH
    values = [
        solve_wavemaker("piston", kh=kh, depth=DEPTH, panels=panels, stroke=1.0).transfer_bem
        for panels in (8, 16, 32, 64)
    ]
    spread = max(values) - min(values)
    assert spread <= 1e-9 * max(abs(v) for v in values)


def test_closed_form_limits_are_pinned() -> None:
    """Long-wave (mass balance) and deep-water limits of the closed form."""
    assert reference.long_wave_limit_error(1e-3) <= 1e-6
    assert reference.deep_water_limit_error(60.0) <= 1e-6


@pytest.mark.parametrize("omega,anchor_value", sorted(ANCHOR_VALUES.items()))
def test_anchor_sheet_numbers_are_reproduced_only_by_the_deep_water_route(
    omega: float, anchor_value: float
) -> None:
    """Pin the audited provenance of the anchor sheet's numbers (and the defect)."""
    reproduced = reference.designer_formula(omega, DEPTH, g=G, wavenumber="deep_water")
    assert abs(reproduced - anchor_value) / anchor_value <= 1e-3
    # ... and they are *not* the Biesel-Havelock transfer function
    closed = reference.biesel_piston(reference.dispersion_k(omega, DEPTH, G) * DEPTH)
    # the anchor numbers are an order of magnitude (or more) below the closed form
    assert closed / anchor_value >= 10.0


def test_verdict_artifact_is_consistent(case) -> None:
    """verdict.json must exist, be a PASS, and match a fresh audit of the refs."""
    verdict = json.loads((CASE_DIR / "verdict.json").read_text())
    assert verdict["mission_id"] == 31572
    assert verdict["round"] == 1
    assert verdict["verdict"] == "PASS"
    assert verdict["tolerance"]["rel_tol"] == ANCHOR_TOLERANCE
    assert verdict["tolerance"]["passed"] is True
    assert verdict["rel_error"]["worst"] <= ANCHOR_TOLERANCE
    # the pinned reference values equal a fresh audit (no hand-copied numbers)
    for entry in case["ref"]:
        omega = float(entry["quantity"].split("= ")[1].split(" rad")[0])
        fresh = reference.biesel_piston(reference.dispersion_k(omega, DEPTH, G) * DEPTH)
        assert abs(entry["value"] - fresh) <= 1e-12
