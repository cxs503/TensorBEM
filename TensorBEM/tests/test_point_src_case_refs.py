"""Regression test: case.json reference values for BEM-2D-ACOUSTIC-POINT-SRC.

Verifies that the reference values in case.json match the exact rigid-cylinder
point-source solution, computed by two independent routes:

  (A) Fourier-BC: directly evaluate dp_I/dr of (i/4)H_0^(1)(k|r-r_s|) on r=a,
      trapezoidal FFT, scattered coeff C_n = -[dp_I/dr]_n / (k H_n^(1)'(ka)).
  (B) Hankel series with the correct 2-D addition theorem
      H_0^(1)(k|r-r_s|) = sum_n J_n(k r_<) H_n^(1)(k r_>) e^{in th}
      (NO i^n phase when summing all integers n) and rigid-BC coeff
      A_n = -(i/4) J_n'(ka) H_n^(1)(kd) / (k H_n^(1)'(ka)).

Before the m35019 correction the case.json reference values were produced by a
buggy formula (spurious i^n phase + J_n(kd) instead of H_n^(1)(kd)), causing
this test to fail.  After the correction the two routes agree to ~1e-17 and
the case.json values match to ~1e-8.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import jv, yv, jvp, yvp


def _h1(n, z):
    return jv(n, z) + 1j * yv(n, z)


def _h1p(n, z):
    return jvp(n, z) + 1j * yvp(n, z)


def _exact_fourier(k, a, d, r, theta, n_max=80, n_theta=4096):
    """Route A: Fourier-BC, direct incident derivative, no addition theorem."""
    theta_g = 2.0 * math.pi * np.arange(n_theta) / n_theta
    R = np.sqrt(a * a + d * d - 2.0 * a * d * np.cos(theta_g))
    dpi_dr = -0.25j * k * _h1(1, k * R) * (a - d * np.cos(theta_g)) / R
    fourier = np.fft.fft(dpi_dr) / n_theta

    x, y = r * math.cos(theta), r * math.sin(theta)
    p_I = 0.25j * _h1(0, k * math.hypot(x - d, y))
    p_S = 0.0j
    for n in range(-n_max, n_max + 1):
        Cn = -fourier[n % n_theta] / (k * _h1p(n, k * a))
        p_S += Cn * _h1(n, k * r) * np.exp(1j * n * theta)
    return p_I + p_S


def _exact_hankel(k, a, d, r, theta, n_max=80):
    """Route B: Hankel series with correct addition theorem (no i^n phase)."""
    p_I = 0.0j
    p_S = 0.0j
    for n in range(-n_max, n_max + 1):
        p_I += 0.25j * jv(n, k * d) * _h1(n, k * r) * np.exp(1j * n * theta)
        An = -0.25j * jvp(n, k * a) * _h1(n, k * d) / (k * _h1p(n, k * a))
        p_S += An * _h1(n, k * r) * np.exp(1j * n * theta)
    return p_I + p_S


CASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks" / "BEM-2D-ACOUSTIC-POINT-SRC" / "case.json"
)


def test_two_routes_agree():
    """The two independent exact-solution routes must agree to ~1e-12."""
    k, a, d, r_far = 1.0, 1.0, 3.0, 10.0
    for theta in [0.0, math.pi / 2, math.pi]:
        pA = _exact_fourier(k, a, d, r_far, theta)
        pB = _exact_hankel(k, a, d, r_far, theta)
        assert abs(pA - pB) < 1e-12, (
            f"Routes disagree at theta={theta}: "
            f"|A-B|={abs(pA - pB):.2e}"
        )


def test_case_json_refs_match_exact():
    """case.json reference values must match the exact solution to ~1e-6.

    Fails on the original (buggy) reference values; passes on the corrected
    values (m35019).
    """
    case = json.loads(CASE_PATH.read_text())
    k, a, d = 1.0, 1.0, 3.0
    r_far = 10.0
    thetas = [0.0, math.pi / 2, math.pi]

    for i, theta in enumerate(thetas):
        ref_val = case["ref"][i]["value"]
        pA = _exact_fourier(k, a, d, r_far, theta)
        pB = _exact_hankel(k, a, d, r_far, theta)
        exact = abs(0.5 * (pA + pB))
        rel_err = abs(ref_val - exact) / exact
        assert rel_err < 1e-6, (
            f"case.json ref[{i}] (theta={math.degrees(theta):.1f}deg) = "
            f"{ref_val:.8f} does not match exact |p_tot| = {exact:.8f} "
            f"(rel err {rel_err:.2e}). "
            f"The reference values must be recomputed from the exact "
            f"rigid-cylinder point-source solution."
        )
