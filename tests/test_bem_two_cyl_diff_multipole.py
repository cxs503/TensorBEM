"""Regression guard: exact two-cylinder multiple-scattering reference.

Pins the four machine-registered reference values of the
``BEM-TWO-CYL-DIFF-MULTIPOLE`` benchmark (mission 33587) so the exact
Fourier-Bessel / Graf solution used as the benchmark's oracle cannot drift.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

_REF_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "BEM-TWO-CYL-DIFF-MULTIPOLE"
    / "reference.py"
)


def _load_reference():
    spec = importlib.util.spec_from_file_location("two_cyl_reference", _REF_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reference():
    return _load_reference()


def test_registered_reference_values(reference):
    sol = reference.multiple_scattering_solution(ka=1.0, d_over_a=3.0, terms=36)
    up = sol["upstream_complex"]
    down = sol["downstream_complex"]
    assert up.real == pytest.approx(-3.8015948034639764, abs=1e-10)
    assert up.imag == pytest.approx(-3.551559684724829, abs=1e-10)
    assert abs(up) == pytest.approx(5.202470494283176, abs=1e-10)
    assert math.degrees(math.atan2(up.imag, up.real)) == pytest.approx(-136.947523255, abs=1e-8)
    assert down.real == pytest.approx(2.4732991772263913, abs=1e-10)
    assert down.imag == pytest.approx(2.8225315558063273, abs=1e-10)
    assert abs(down) == pytest.approx(3.7528513431244823, abs=1e-10)
    assert math.degrees(math.atan2(down.imag, down.real)) == pytest.approx(48.7728946715, abs=1e-8)


def test_harmonic_truncation_converged(reference):
    base = reference.multiple_scattering_solution(ka=1.0, d_over_a=3.0, terms=36)
    for terms in (24, 30, 44):
        alt = reference.multiple_scattering_solution(ka=1.0, d_over_a=3.0, terms=terms)
        assert abs(alt["upstream_complex"] - base["upstream_complex"]) < 1e-10
        assert abs(alt["downstream_complex"] - base["downstream_complex"]) < 1e-10


def test_isolated_cylinder_limit_is_maccamy_fuchs(reference):
    """As the spacing grows the load must approach the MacCamy-Fuchs pile load."""
    sol = reference.multiple_scattering_solution(ka=1.0, d_over_a=800.0, terms=48)
    single = 4.0 / complex(0.32514710428464365, 0.8694697998952924)  # 4 / H_1'(1)
    # the upstream phasor carries exp(-i k d/2); undo it before comparison.
    # In 2-D the cylindrical scattered wave decays only like (k d)**-0.5, so the
    # residual interaction at k d = 800 is ~2-3% (verified: 5.2% at kd=200,
    # 2.6% at kd=800, 1.3% at kd=3200).
    up = sol["upstream_complex"] * complex(math.cos(400.0), math.sin(400.0))
    assert abs(up - single) / abs(single) < 0.04
    assert abs(sol["downstream_complex"] * complex(math.cos(-400.0), math.sin(-400.0)) - single) / abs(single) < 0.04
