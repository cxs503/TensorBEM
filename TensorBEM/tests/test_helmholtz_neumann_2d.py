"""Regression test: 2-D rigid cylinder point-source scattering (Neumann BEM).

Verifies the direct total-potential Neumann solver
``solve_helmholtz_neumann_direct`` against an independent exact solution
(Fourier expansion of the rigid boundary condition, no addition theorem).

Before the R1 fix the benchmark runner augmented this system with Dirichlet
CHIEF rows, which are redundant for the Neumann problem and made the matrix
exactly singular (LinAlgError).  This test fails on that code path and passes
on the corrected boundary-only system.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import jv, yv, jvp, yvp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tensorbem.geometry import PanelMesh
from tensorbem.helmholtz import (
    assemble_helmholtz_double_layer,
    solve_helmholtz_neumann_direct,
)


def _h1(n, z):
    return jv(n, z) + 1j * yv(n, z)


def _h1p(n, z):
    return jvp(n, z) + 1j * yvp(n, z)


def _exact_fourier_far_field(k, a, d, r, theta, n_max=60, n_theta=4096):
    """Exact total pressure at (r, theta); rigid BC via direct incident derivative."""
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


def _bem_far_field(panels, a, ka, d, r_far, panel_nodes=12):
    k = ka / a
    angles = np.linspace(0, 2.0 * math.pi, panels, endpoint=False)
    vertices = np.column_stack([a * np.cos(angles), a * np.sin(angles)])
    mesh = PanelMesh(vertices)
    xs, ys = d, 0.0
    centers = mesh.centers
    dists = np.hypot(centers[:, 0] - xs, centers[:, 1] - ys)
    phi_I = 0.25j * _h1(0, k * dists)
    phi, _m, _c = solve_helmholtz_neumann_direct(mesh, k, phi_I, panel_nodes=panel_nodes)
    out = {}
    for theta in (0.0, math.pi / 2, math.pi):
        xf, yf = r_far * math.cos(theta), r_far * math.sin(theta)
        H_far = assemble_helmholtz_double_layer(
            mesh, k, targets=np.array([[xf, yf]]), panel_nodes=panel_nodes
        )
        phi_S = (H_far @ phi)[0]
        dist_f = math.hypot(xf - xs, yf - ys)
        out[theta] = abs(0.25j * _h1(0, k * dist_f) + phi_S)
    return out


class TestNeumannPointSource:
    def test_far_field_matches_exact(self):
        """BEM far-field |p_tot| must match the exact solution to < 2%."""
        a, ka, d = 1.0, 1.0, 3.0
        k = ka / a
        r_far = 10.0
        panels = 256
        got = _bem_far_field(panels, a, ka, d, r_far)
        for theta in (0.0, math.pi / 2, math.pi):
            exact = abs(_exact_fourier_far_field(k, a, d, r_far, theta))
            rel = abs(got[theta] - exact) / exact
            assert rel < 0.02, f"theta={math.degrees(theta)}: rel={rel:.4f}"

    def test_system_well_conditioned(self):
        """At ka=1.0 (no interior Neumann irregular frequency) the boundary-only
        system must be well-conditioned (the old CHIEF-augmented system was
        exactly singular)."""
        a, ka, d = 1.0, 1.0, 3.0
        k = ka / a
        panels = 256
        angles = np.linspace(0, 2.0 * math.pi, panels, endpoint=False)
        vertices = np.column_stack([a * np.cos(angles), a * np.sin(angles)])
        mesh = PanelMesh(vertices)
        xs, ys = d, 0.0
        centers = mesh.centers
        dists = np.hypot(centers[:, 0] - xs, centers[:, 1] - ys)
        phi_I = 0.25j * _h1(0, k * dists)
        _phi, matrix, cond = solve_helmholtz_neumann_direct(mesh, k, phi_I)
        assert cond < 10.0, f"unexpectedly ill-conditioned: cond={cond}"
        # The matrix must be nonsingular (finite solve, no LinAlgError).
        assert np.all(np.isfinite(_phi))

    def test_mesh_convergence(self):
        """Far-field |p_tot| should be mesh-independent (converged) at ka=1.0."""
        a, ka, d = 1.0, 1.0, 3.0
        r_far = 10.0
        vals = {}
        for panels in (128, 256):
            got = _bem_far_field(panels, a, ka, d, r_far)
            vals[panels] = got[0.0]
        # Converged: the two resolutions agree to < 1%.
        rel = abs(vals[256] - vals[128]) / vals[256]
        assert rel < 0.01, f"mesh not converged: {rel:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
