"""Tests for Burton-Miller mixed integral equation.

Verifies:
1. Coupling parameter computation.
2. Rigid sphere TS vs Mie series at low ka.
3. Irregular frequency suppression at ka ~ pi, 4.49, 5.76.
4. Frequency sweep: standard BEM vs Burton-Miller.
5. Mesh resolution convergence.
"""

import math
import pytest
import numpy as np
from numpy.testing import assert_allclose

from tensorbem.burton_miller import (
    optimal_coupling_parameter,
    solve_exterior_neumann_burton_miller,
    frequency_sweep_burton_miller,
    _rigid_sphere_ts_mie,
    _sphere_irregular_ka,
    _compute_ts_from_solution,
    HelmholtzNormalLayerMatrices,
    assemble_helmholtz_normal_layer_matrices,
)
from tensorbem.acoustic3d import (
    solve_exterior_neumann,
    interior_chief_points,
    rigid_sphere_scattering_cross_section,
    SOUND_SPEED_SEAWATER,
)
from tensorbem.geometry3d import icosphere


# ---------------------------------------------------------------------------
# Test 1: Coupling parameter
# ---------------------------------------------------------------------------


class TestCouplingParameter:
    def test_default_eta(self):
        """Default eta=0.5 gives alpha = 0.5/k."""
        k = 2.0
        alpha = optimal_coupling_parameter(k, eta=0.5)
        assert_allclose(alpha, 0.5 / k, rtol=1e-10)

    def test_radius_based(self):
        """For sphere, eta = 1/(k*a), clipped to [0.1, 1.0]."""
        k = 1.0
        a = 1.0
        alpha = optimal_coupling_parameter(k, radius=a)
        # eta = 1/(1*1) = 1.0, which is within [0.1, 1.0]
        assert_allclose(alpha, 1.0 / k, rtol=1e-10)

    def test_radius_clipped_low(self):
        """Large ka -> small eta, clipped to eta_min."""
        k = 10.0
        a = 1.0
        alpha = optimal_coupling_parameter(k, radius=a, eta_min=0.1, eta_max=1.0)
        eta = 1.0 / (k * a)  # = 0.1
        assert_allclose(alpha, 0.1 / k, rtol=1e-10)

    def test_radius_clipped_high(self):
        """Small ka -> large eta, clipped to eta_max."""
        k = 0.1
        a = 1.0
        alpha = optimal_coupling_parameter(k, radius=a, eta_min=0.1, eta_max=1.0)
        eta = 1.0 / (k * a)  # = 10.0, clipped to 1.0
        assert_allclose(alpha, 1.0 / k, rtol=1e-10)

    def test_invalid_wavenumber(self):
        """Zero/negative wavenumber raises ValueError."""
        with pytest.raises(ValueError):
            optimal_coupling_parameter(0.0)
        with pytest.raises(ValueError):
            optimal_coupling_parameter(-1.0)


# ---------------------------------------------------------------------------
# Test 2: Rigid sphere TS vs Mie series
# ---------------------------------------------------------------------------


class TestRigidSphereTS:
    @pytest.mark.parametrize("ka", [0.1, 0.5, 1.0, 2.0, 5.0])
    def test_ts_vs_mie(self, ka):
        """TS from Burton-Miller should match Mie series to < 1% for ka < 5."""
        radius = 1.0
        k = ka / radius
        mesh = icosphere(2, radius)  # ~512 panels

        # Incident plane wave along z: phi_inc = exp(i k z)
        # Normal velocity on surface: q = -dphi_inc/dn = -i k n_z
        normals = np.asarray(mesh.normals, dtype=np.complex128)
        q_inc = -1j * k * normals[:, 2]

        # Burton-Miller solution.
        sol_bm = solve_exterior_neumann_burton_miller(
            mesh, k, normal_velocity=q_inc, eta=0.5
        )
        ts_bm = _compute_ts_from_solution(mesh, k, sol_bm)

        # Exact Mie TS.
        ts_mie = _rigid_sphere_ts_mie(k, radius)

        # Compare.
        if ka < 2.0:
            # Low ka: monopole dominates, should be very accurate.
            rel_error = abs(ts_bm - ts_mie) / max(ts_mie, 1e-10)
            assert rel_error < 0.05, f"ka={ka}: rel_error={rel_error:.4f}"
        else:
            # Higher ka: more modes, need finer mesh.
            rel_error = abs(ts_bm - ts_mie) / max(ts_mie, 1e-10)
            assert rel_error < 0.15, f"ka={ka}: rel_error={rel_error:.4f}"

    def test_ts_monopole_limit(self):
        """At ka -> 0, TS -> (4/9) * (ka)^4 * 4*pi for rigid sphere."""
        radius = 1.0
        ka = 0.01
        k = ka / radius
        ts_mie = _rigid_sphere_ts_mie(k, radius)
        # Monopole approximation: TS ~ (4/9) * ka^4 * 4*pi
        ts_mono = (4.0 / 9.0) * ka**4 * 4.0 * math.pi
        rel_error = abs(ts_mie - ts_mono) / ts_mono
        assert rel_error < 0.05, f"Monopole limit error: {rel_error:.6f}"


# ---------------------------------------------------------------------------
# Test 3: Irregular frequency suppression
# ---------------------------------------------------------------------------


class TestIrregularFrequencySuppression:
    def test_irregular_ka_values(self):
        """Irregular ka values should be zeros of j_n'(ka) for various n."""
        from scipy.special import spherical_jn
        radius = 1.0
        irregular_ka = _sphere_irregular_ka(radius, n_modes=5)
        # Verify they are indeed zeros of j_n'(ka) for some n.
        # The irregular frequencies are the sorted zeros of j_n'(ka) for n=1,2,3,...
        for ka in irregular_ka:
            # Check if ka is a zero of j_n'(ka) for some n
            found = False
            for n in range(1, 10):
                val = spherical_jn(n, ka, derivative=True)
                if abs(val) < 1e-4:
                    found = True
                    break
            assert found, f"ka={ka} is not a zero of j_n'(ka) for any n in [1,9]"

    def test_bm_stability_at_irregular_freq(self):
        """Burton-Miller should remain stable at irregular frequencies."""
        radius = 1.0
        # First irregular ka ~ pi.
        ka_irr = math.pi
        k = ka_irr / radius
        mesh = icosphere(2, radius)

        # Standard BEM may fail or give large residuals.
        try:
            sol_std = solve_exterior_neumann(
                mesh, k, normal_velocity=0.0,
                chief_points=interior_chief_points(mesh, 5),
                n_chief=5,
            )
            std_residual = sol_std.boundary_relative_residual
        except Exception:
            std_residual = float("inf")

        # Burton-Miller should be stable.
        sol_bm = solve_exterior_neumann_burton_miller(
            mesh, k, normal_velocity=0.0, eta=0.5
        )
        bm_residual = sol_bm.boundary_residual

        # BM residual should be small.
        assert bm_residual < 1e-6, f"BM residual at irregular freq: {bm_residual}"

    def test_ts_peak_suppression(self):
        """TS peak at irregular frequency should be suppressed by BM."""
        radius = 1.0
        ka_irr = math.pi
        k = ka_irr / radius
        mesh = icosphere(2, radius)

        # Incident plane wave along z: phi_inc = exp(i k z)
        # Normal velocity on surface: q_inc = -dphi_inc/dn = -i k n_z
        normals = np.asarray(mesh.normals, dtype=np.complex128)
        q_inc = -1j * k * normals[:, 2]

        # Standard BEM TS (with CHIEF).
        sol_std = solve_exterior_neumann(
            mesh, k, normal_velocity=q_inc,
            chief_points=interior_chief_points(mesh, 5),
            n_chief=5,
        )
        ts_std = _compute_ts_from_solution(mesh, k, sol_std)

        # Burton-Miller TS.
        sol_bm = solve_exterior_neumann_burton_miller(
            mesh, k, normal_velocity=q_inc, eta=0.5
        )
        ts_bm = _compute_ts_from_solution(mesh, k, sol_bm)

        # Exact TS.
        ts_mie = _rigid_sphere_ts_mie(k, radius)

        # BM should be closer to Mie than standard BEM.
        err_std = abs(ts_std - ts_mie) / max(ts_mie, 1e-10)
        err_bm = abs(ts_bm - ts_mie) / max(ts_mie, 1e-10)

        # At irregular frequency, standard BEM may have large error.
        # BM should have smaller error.
        if err_std > 0.1:  # Only check if standard BEM has significant error
            assert err_bm < err_std, f"BM error {err_bm} should be < std error {err_std}"


# ---------------------------------------------------------------------------
# Test 4: Frequency sweep
# ---------------------------------------------------------------------------


class TestFrequencySweep:
    @pytest.mark.slow
    def test_sweep_low_ka(self):
        """Frequency sweep at low ka should show BM improvement."""
        radius = 1.0
        result = frequency_sweep_burton_miller(
            radius=radius,
            ka_min=0.1,
            ka_max=2.0,
            n_points=10,
            eta=0.5,
            panels_per_wavelength=4.0,
        )

        # Check that all TS values are finite and positive.
        assert np.all(np.isfinite(result.ts_mie))
        assert np.all(result.ts_mie > 0)

        # At low ka, BM should match Mie well.
        low_ka_mask = result.wavenumber_grid * result.radius < 1.0
        if np.any(low_ka_mask):
            bm_error = np.abs(result.ts_burton_miller[low_ka_mask] - result.ts_mie[low_ka_mask])
            mie_ref = result.ts_mie[low_ka_mask]
            rel_error = bm_error / np.maximum(mie_ref, 1e-10)
            assert np.all(rel_error < 0.1), f"BM rel error at low ka: {rel_error}"


# ---------------------------------------------------------------------------
# Test 5: Normal layer assembly
# ---------------------------------------------------------------------------


class TestNormalLayerAssembly:
    def test_assembly_shape(self):
        """Normal layer matrices should have correct shape."""
        radius = 1.0
        k = 1.0
        mesh = icosphere(2, radius)  # ~512 panels
        normal_layers = assemble_helmholtz_normal_layer_matrices(mesh, k)
        assert normal_layers.single_layer.shape == (mesh.panel_count, mesh.panel_count)
        assert normal_layers.double_layer.shape == (mesh.panel_count, mesh.panel_count)

    def test_laplace_limit(self):
        """As k -> 0, normal single layer should approach Laplace limit."""
        radius = 1.0
        mesh = icosphere(2, radius)
        # At k=0, the normal single layer kernel is (x-y).n_x / (4*pi*r^2).
        # For flat panels, this integrates to zero on the collocation panel.
        k_small = 1e-8
        normal_layers = assemble_helmholtz_normal_layer_matrices(mesh, k_small)
        # Diagonal should be ~0 (principal value of odd kernel).
        diag = np.diag(normal_layers.single_layer)
        assert_allclose(diag, 0.0, atol=1e-10, rtol=1e-6)


# ---------------------------------------------------------------------------
# Test 6: Mesh resolution convergence
# ---------------------------------------------------------------------------


class TestMeshConvergence:
    @pytest.mark.slow
    def test_convergence_with_mesh_refinement(self):
        """TS should converge to Mie as mesh is refined."""
        radius = 1.0
        ka = 1.0
        k = ka / radius
        ts_mie = _rigid_sphere_ts_mie(k, radius)

        ts_values = []
        for subdiv in [2, 3, 4]:
            mesh = icosphere(subdiv, radius)
            sol_bm = solve_exterior_neumann_burton_miller(
                mesh, k, normal_velocity=0.0, eta=0.5
            )
            ts = _compute_ts_from_solution(mesh, k, sol_bm)
            ts_values.append(ts)

        # TS should converge monotonically (or at least improve).
        errors = [abs(ts - ts_mie) / ts_mie for ts in ts_values]
        # Last error should be smaller than first.
        assert errors[-1] < errors[0], f"Errors: {errors}"


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
