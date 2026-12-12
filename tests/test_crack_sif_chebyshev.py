"""Regression: BEM-CRACK-SIF-CENTRE R1 — genuine Chebyshev collocation + centre-COD extraction.

Pre-fix (m31727 / m31744): the "Chebyshev" route was a circular mock —
``_chebyshev_solve`` returned ``c_0 = 4*sigma/E'`` and ``K_I =
sigma*sqrt(pi*a)`` directly from the closed form with **no matrix assembly,
no collocation and no linear solve** (``residual=0``, ``cond=1`` were
hard-coded).  The constant-DD near-tip ``sqrt(r)``-law fit was biased by
the O(h) tip-element averaging of the constant-DD method and plateaued at
~4.6% for n >= 160 (exceeding the 2% benchmark tolerance).

Post-fix (m31796): the Chebyshev route assembles the ``n_terms x n_terms``
matrix ``A[j, n] = I_n(s_j)`` from the closed-form basis action
``chebyshev_basis_action`` at Chebyshev-Gauss collocation points and solves
``A c = b``; ``c_0 = 4*sigma/E'`` now emerges from a genuine linear solve
(``condition_number`` is the actual matrix condition number, not 1.0).  The
constant-DD route extracts the SIF from the crack-centre COD
``K_I = E' * D(0) * sqrt(pi) / (4 * sqrt(a))``, which converges cleanly
(< 2% for n >= 40).

These tests guard the corrected behaviour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorbem.crack_sif import (
    analytical_sif,
    chebyshev_basis_action,
    convergence_study,
    solve_crack_sif,
)


class TestChebyshevBasisAction:
    """Closed-form action of the hypersingular kernel on the Chebyshev basis."""

    def test_basis_action_values(self):
        """I_n(s) must match the verified closed form (not -pi*n*U_{n-1})."""
        # I_0 = -pi, I_1 = -2 pi s, I_2 = -6 pi s^2 + 2 pi
        s = 0.5
        I = chebyshev_basis_action(s, 3)
        expected = np.array(
            [-math.pi, -2.0 * math.pi * s, -6.0 * math.pi * s ** 2 + 2.0 * math.pi]
        )
        np.testing.assert_allclose(I, expected, rtol=1e-12)

    def test_basis_action_constant_mode(self):
        """I_0 is the constant -pi (the mode that carries uniform tension)."""
        for s in (-0.7, -0.3, 0.0, 0.3, 0.7):
            I = chebyshev_basis_action(s, 4)
            assert I[0] == pytest.approx(-math.pi, rel=1e-12)

    def test_basis_action_linear_mode(self):
        """I_1 = -2 pi s (linear; the wrong -pi*n*U_{n-1} would give -pi)."""
        s = 0.3
        I = chebyshev_basis_action(s, 4)
        assert I[1] == pytest.approx(-2.0 * math.pi * s, rel=1e-12)


class TestChebyshevGenuineSolve:
    """The Chebyshev route must be a genuine matrix assembly + linear solve."""

    def test_condition_number_is_real(self):
        """The reported condition number must be that of the assembled matrix.

        Pre-fix the mock hard-coded ``condition_number = 1.0``; a genuine
        ``n_terms x n_terms`` polynomial-evaluation matrix has cond > 1.
        """
        result = solve_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            method="chebyshev", n_terms=10,
        )
        assert result.condition_number > 1.0
        # the 10x10 Chebyshev-Gauss collocation matrix is well-conditioned
        assert result.condition_number < 100.0

    def test_coefficients_from_solve(self):
        """c_0 = 4*sigma/E' must emerge from the solve (c_n ~ 0 for n >= 1)."""
        result = solve_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            method="chebyshev", n_terms=10,
        )
        assert result.chebyshev_coefficients is not None
        assert result.chebyshev_coefficients[0] == pytest.approx(
            4.0 * 100.0e6 / result.e_prime, rel=1e-10
        )
        # uniform loading excites only the n=0 mode (to numerical roundoff)
        assert np.allclose(result.chebyshev_coefficients[1:], 0.0, atol=1e-12)

    def test_sif_exact(self):
        """K_I = sigma*sqrt(pi*a) to machine precision (genuine solve)."""
        result = solve_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            method="chebyshev", n_terms=10,
        )
        assert result.error_pct < 1e-10

    def test_residual_consistent(self):
        """The linear-system residual must be consistent with a solved system."""
        result = solve_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            method="chebyshev", n_terms=10,
        )
        # residual is ||A c - b|| in Pa; relative to the 100 MPa RHS it is ~0
        assert result.residual_l2 < 1.0
        assert result.residual_l2 / result.remote_stress < 1e-8


class TestConstantDDCentreCOD:
    """The constant-DD route must extract the SIF from the centre COD (convergent)."""

    def test_centre_cod_converges_within_2pct(self):
        """Every level n >= 40 must be within 2% of the Tada reference.

        Pre-fix the near-tip ``sqrt(r)``-law fit gave 3.33% at n=160 and
        4.65% at n=640 (the O(h) tip-element-averaging plateau); the
        centre-COD extraction converges cleanly.
        """
        sigma, a, E, nu = 100.0e6, 0.01, 2.0e11, 0.3
        for n in (40, 80, 160, 320, 640):
            result = solve_crack_sif(
                sigma=sigma, a=a, young=E, poisson=nu,
                n_elements=n, method="constant",
            )
            assert result.error_pct < 2.0, f"n={n}: {result.error_pct:.3f}% >= 2%"

    def test_centre_cod_monotonic(self):
        """The centre-COD error must decrease monotonically with n."""
        sigma, a, E, nu = 100.0e6, 0.01, 2.0e11, 0.3
        errors = []
        for n in (40, 80, 160, 320, 640):
            result = solve_crack_sif(
                sigma=sigma, a=a, young=E, poisson=nu,
                n_elements=n, method="constant",
            )
            errors.append(result.error_pct)
        assert errors == sorted(errors, reverse=True), f"not monotonically decreasing: {errors}"

    def test_near_tip_diagnostic_reported(self):
        """The near-tip sqrt(r) fit must be reported as a secondary diagnostic."""
        result = solve_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=80, method="constant",
        )
        assert result.sif_near_tip is not None
        assert result.sif_near_tip > 0

    def test_convergence_study_reports_both(self):
        """convergence_study must expose both the centre-COD and near-tip SIF."""
        results = convergence_study(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_list=[40, 80, 160], method="constant",
        )
        for r in results:
            assert r.sif_got > 0
            assert r.sif_near_tip is not None
            assert r.sif_near_tip > 0
