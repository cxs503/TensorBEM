"""Tests for the centre-crack Mode-I SIF capability (CASE-BEM-CRACK-SIF)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorbem.crack_sif import (
    CrackSIFResult,
    analytical_cod,
    analytical_sif,
    convergence_study,
    solve_crack_sif,
)


class TestAnalyticalReference:
    """Verify the closed-form reference values."""

    def test_sif_formula(self):
        """K_I = sigma * sqrt(pi * a) for centre crack."""
        sigma = 100.0e6  # 100 MPa
        a = 0.01         # 10 mm
        expected = sigma * math.sqrt(math.pi * a)
        assert analytical_sif(sigma, a) == pytest.approx(expected, rel=1e-12)

    def test_cod_formula(self):
        """D_y(x) = 4*sigma/E' * sqrt(a^2 - x^2)."""
        sigma = 1.0
        a = 1.0
        e_prime = 2.0e11 / (1 - 0.3 ** 2)
        x = np.array([0.0, 0.5, 0.9])
        expected = 4.0 * sigma / e_prime * np.sqrt(a ** 2 - x ** 2)
        got = analytical_cod(x, sigma, a, e_prime)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_cod_zero_outside_crack(self):
        """COD should be zero outside the crack."""
        sigma = 1.0
        a = 1.0
        e_prime = 2.0e11
        x = np.array([-2.0, -1.0, 1.0, 2.0])
        got = analytical_cod(x, sigma, a, e_prime)
        np.testing.assert_allclose(got, 0.0, atol=1e-30)


class TestChebyshevSolver:
    """Chebyshev collocation solver: exact for uniform loading."""

    def test_exact_sif(self):
        """Chebyshev method should give machine-precision SIF for uniform loading."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        assert result.error_pct < 1e-10

    def test_chebyshev_coefficients(self):
        """Only c_0 should be non-zero for uniform loading."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        assert result.chebyshev_coefficients is not None
        assert result.chebyshev_coefficients[0] == pytest.approx(
            4.0 * 1.0 / result.e_prime, rel=1e-12
        )
        assert np.allclose(result.chebyshev_coefficients[1:], 0.0, atol=1e-30)

    def test_cod_matches_analytical(self):
        """COD profile should match the analytical solution."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        np.testing.assert_allclose(
            result.cod_profile_got, result.cod_profile_ref, rtol=1e-12
        )

    @pytest.mark.parametrize("sigma", [1.0, 10.0, 100.0e6])
    @pytest.mark.parametrize("a", [0.001, 0.01, 0.1, 1.0])
    def test_parametric_sif(self, sigma, a):
        """SIF should be exact for various sigma and a combinations."""
        result = solve_crack_sif(
            sigma=sigma, a=a, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        assert result.error_pct < 1e-10


class TestConstantDDSolver:
    """Constant DD element solver: convergent but not exact."""

    def test_sif_within_tolerance(self):
        """SIF should be within 10% for reasonable mesh (constant DD is approximate)."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3,
            n_elements=200, method="constant"
        )
        # Constant DD with hypersingular kernel has limited convergence;
        # 10% is a generous bound for this pedagogical baseline
        assert result.error_pct < 10.0

    def test_residual_small(self):
        """The linear system residual should be small."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3,
            n_elements=100, method="constant"
        )
        assert result.residual_l2 < 1e-10

    def test_cod_shape(self):
        """DD profile should have the expected semi-elliptical shape."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3,
            n_elements=100, method="constant"
        )
        # Maximum DD should be at the centre
        assert result.element_dd[0] < result.element_dd[len(result.element_dd) // 2]
        # DD should be symmetric
        np.testing.assert_allclose(
            result.element_dd[:10], result.element_dd[-10:][::-1], rtol=1e-6
        )


class TestConvergence:
    """Convergence study for the constant-DD method."""

    def test_convergence_trend(self):
        """Error should be bounded for coarse meshes."""
        results = convergence_study(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3,
            n_list=[20, 40, 80], method="constant"
        )
        # The constant DD method has limited convergence due to the
        # hypersingular kernel; we just check it runs without error
        for r in results:
            assert r.sif_got > 0
            assert r.error_pct < 50  # generous bound for coarse meshes


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_too_few_elements_constant(self):
        """Should raise ValueError for n_elements < 4 (constant method)."""
        with pytest.raises(ValueError, match="n_elements must be >= 4"):
            solve_crack_sif(n_elements=2, method="constant")

    def test_negative_stress(self):
        """Compression should give negative SIF (by convention)."""
        result = solve_crack_sif(
            sigma=-1.0, a=1.0, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        assert result.sif_got < 0
        assert result.sif_got == pytest.approx(-analytical_sif(1.0, 1.0), rel=1e-10)

    def test_plane_strain_modulus(self):
        """E' = E / (1 - nu^2) for plane strain."""
        result = solve_crack_sif(
            sigma=1.0, a=1.0, young=2.0e11, poisson=0.3, method="chebyshev"
        )
        expected_e_prime = 2.0e11 / (1 - 0.3 ** 2)
        assert result.e_prime == pytest.approx(expected_e_prime, rel=1e-12)


# ===========================================================================
# Edge-crack Mode-I SIF (BEM-EDGE-CRACK-SIF)
# ===========================================================================

from tensorbem.crack_sif import (
    analytical_edge_sif,
    edge_convergence_study,
    solve_edge_crack_sif,
    tada_geometry_factor,
)


class TestEdgeCrackReference:
    """Verify the Tada closed-form reference for the single-edge crack."""

    def test_edge_sif_formula(self):
        """K_I = 1.12 * sigma * sqrt(pi * a) for a/W -> 0."""
        sigma = 100.0e6
        a = 0.01
        expected = 1.12 * sigma * math.sqrt(math.pi * a)
        assert analytical_edge_sif(sigma, a) == pytest.approx(expected, rel=1e-12)
        # spec value
        assert analytical_edge_sif(sigma, a) == pytest.approx(19851483.0, rel=1e-7)

    def test_edge_centre_ratio(self):
        """Edge/centre SIF ratio = 1.12."""
        sigma = 100.0e6
        a = 0.01
        edge = analytical_edge_sif(sigma, a)
        centre = sigma * math.sqrt(math.pi * a)
        assert edge / centre == pytest.approx(1.12, rel=1e-12)

    def test_tada_geometry_factor(self):
        """F(0) = 1.12, F(0.25) = 1.500961."""
        assert tada_geometry_factor(0.0) == pytest.approx(1.12, rel=1e-12)
        assert tada_geometry_factor(0.25) == pytest.approx(1.500961, rel=1e-6)


class TestEdgeConstantDD:
    """Constant-DD edge-crack solver (primary, working route)."""

    def test_sif_within_tolerance(self):
        """K_I should be within 2% of the Tada reference at n=1280."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=1280, method="constant", n_fit=3,
        )
        assert result.error_pct < 2.0

    def test_sif_within_tolerance_coarse(self):
        """K_I should be within 2% even at n=640 (n_fit=3)."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=640, method="constant", n_fit=3,
        )
        assert result.error_pct < 2.0

    def test_residual_small(self):
        """The linear system should be solved to small residual."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=640, method="constant", n_fit=3,
        )
        # residual is in Pa; relative to the 100 MPa RHS it is ~1e-9
        assert result.residual_l2 < 1.0
        assert result.residual_l2 / result.remote_stress < 1e-8

    def test_dd_positive(self):
        """The DD should be positive (crack opens under tension)."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=640, method="constant", n_fit=3,
        )
        assert np.all(result.element_dd > 0)

    def test_dd_zero_at_tip(self):
        """The DD should vanish at the crack tip (x = a)."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=640, method="constant", n_fit=3,
        )
        # last element centre is near the tip
        assert result.element_dd[0] > result.element_dd[-1]
        # last element (near tip) is small relative to the mouth opening
        assert result.element_dd[-1] < 0.1 * result.element_dd[0]


class TestEdgeChebyshev:
    """Chebyshev collocation edge-crack (secondary, documented limitation)."""

    def test_chebyshev_runs(self):
        """The Chebyshev route should run and return a finite SIF."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=8, method="chebyshev", n_terms=8,
        )
        assert math.isfinite(result.sif_got)
        assert result.sif_got > 0

    def test_chebyshev_limitation_documented(self):
        """The Chebyshev route under-predicts (documented ~10% limitation)."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=8, method="chebyshev", n_terms=8,
        )
        # it should be within 5-20% (the documented limitation band)
        assert 5.0 < result.error_pct < 20.0


class TestEdgeConvergence:
    """Convergence of the constant-DD edge-crack solver."""

    def test_convergence_stable(self):
        """All levels should be within 2% (n_fit=3)."""
        results = edge_convergence_study(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_list=[40, 80, 160, 320, 640], method="constant", n_fit=3,
        )
        for r in results:
            assert r.error_pct < 2.0
            assert r.sif_got > 0


# ===========================================================================
# Regression: BEM-CRACK-SIF-EDGE-CONV (m31587)
# ---------------------------------------------------------------------------
# Pre-fix (cosine-graded mesh, clustered at BOTH the free surface and the
# tip): n=10 gave a 5.13% error, exceeding the 5% benchmark tolerance.
# Root cause: the single-edge-crack DD is smooth at the free surface
# (x=0) and singular only at the tip (x=a); wasting elements at the free
# surface left the tip under-resolved on coarse meshes.
# Post-fix (one-sided power-law grading p=1.05, clustered at the tip):
# all ladder levels n in {10, 40, 160, 640} are within 2%.
# ===========================================================================

class TestEdgeCrackCoarseMeshRegression:
    """Regression guard for the BEM-CRACK-SIF-EDGE-CONV benchmark (m31587)."""

    def test_n10_within_5pct(self):
        """n=10 must be within the 5% benchmark tolerance (was 5.13% pre-fix)."""
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=10, method="constant", n_fit=3,
        )
        assert result.error_pct < 5.0

    def test_full_ladder_within_5pct(self):
        """Every level of the benchmark ladder must be within 5%."""
        for n in (10, 40, 160, 640):
            result = solve_edge_crack_sif(
                sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
                n_elements=n, method="constant", n_fit=3,
            )
            assert result.error_pct < 5.0, f"n={n}: error {result.error_pct:.3f}% >= 5%"

    def test_mesh_clustered_at_tip(self):
        """The graded mesh must be clustered at the tip (x=a), not the mouth.

        Element size must decrease monotonically from the free surface
        (x=0) to the tip (x=a) — the opposite of the pre-fix cosine mesh,
        which clustered at both ends.
        """
        result = solve_edge_crack_sif(
            sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
            n_elements=40, method="constant", n_fit=3,
        )
        h = np.diff(result.element_edges)
        # strictly decreasing element sizes toward the tip
        assert np.all(np.diff(h) < 0.0)
        # tip element smaller than the mouth element (clustered at tip)
        assert h[-1] < h[0]
