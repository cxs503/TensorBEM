"""Regression test: 2-D rigid-cylinder Helmholtz far-field (single+double layer).

The exterior Helmholtz scattered field of a rigid (Neumann) cylinder is

    p_s(x) = int_Gamma [G_k(x,y) dp_s/dn(y) - p_s(y) dG_k(x,y)/dn(y)] ds

with ``dp_s/dn = -dp_I/dn``.  With the module's double-layer operator
``H_k = -int dG_k/dn ds`` (opposite sign of the standard double layer) this
evaluates as ``p_s = -S dp_I/dn - H p_s`` -- a single-layer term of the
incident normal derivative plus the double-layer term of the scattered
boundary potential.  The double-layer-only evaluation ``H p_s`` (used by the
original BEM-2D-ACOUSTIC-CYL benchmark) is missing the single-layer term and
is wrong by O(1).

Reference: full/even Hankel expansion
``p_s = p0 [A_0 H_0(kr) + 2 sum_{n>=1} A_n H_n(kr) cos(n theta)]`` with
``A_n = -i^n J_n'(ka)/H_n'(ka)`` (Morse & Ingard 1968, Ch. 9).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import jv, jvp, yv, yvp

from tensorbem import (
    assemble_helmholtz_double_layer,
    assemble_helmholtz_single_layer,
    regular_polygon,
    solve_helmholtz_diffraction,
)


def _hankel_even(ka: float, kr: float, angles: np.ndarray, n_terms: int = 60) -> np.ndarray:
    """Full/even Hankel expansion of the rigid-cylinder scattered field."""
    an = np.array(
        [-1j**n * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka)) for n in range(n_terms + 1)]
    )
    hn = np.array([jv(n, kr) + 1j * yv(n, kr) for n in range(n_terms + 1)])
    ns = np.arange(1, n_terms + 1)
    return an[0] * hn[0] + 2.0 * np.sum(
        an[1:, None] * hn[1:, None] * np.cos(ns[:, None] * angles[None, :]), axis=0
    )


class TestHelmholtzFarField:
    def test_single_layer_external_matches_direct_quadrature(self) -> None:
        a, ka, panels = 0.1, 1.0, 64
        k = ka / a
        mesh = regular_polygon(panels, a)
        r_far = 10.0 * a
        angles = np.array([0.0, math.pi / 2.0, math.pi])
        pts = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))

        s = assemble_helmholtz_single_layer(mesh, k, targets=pts, panel_nodes=12)

        # Direct Gauss-Legendre quadrature of G_k = (i/4) H_0^(1)(k r).
        from numpy.polynomial.legendre import leggauss

        nodes, wts = leggauss(12)
        frac = 0.5 * (nodes + 1.0)
        quad = mesh.vertices[:, None, :] + frac[None, :, None] * mesh.vectors[:, None, :]
        s_direct = np.zeros((len(pts), 64), dtype=complex)
        for ti, t in enumerate(pts):
            r = np.linalg.norm(quad - t[None, None, :], axis=2)
            g = 0.25j * (jv(0, k * r) + 1j * yv(0, k * r))
            s_direct[ti] = 0.5 * np.sum(g * wts[None, :] * mesh.lengths[:, None], axis=1)
        np.testing.assert_allclose(s, s_direct, rtol=1.0e-12, atol=1.0e-14)

    def test_far_field_single_plus_double_layer_matches_hankel(self) -> None:
        a, ka = 0.1, 1.0
        k = ka / a
        r_far = 10.0 * a
        angles = np.array([0.0, math.pi / 2.0, math.pi])
        pts = np.column_stack((r_far * np.cos( angles), r_far * np.sin(angles)))
        ref = _hankel_even(ka, k * r_far, angles)

        for panels in (64, 128, 256):
            mesh = regular_polygon(panels, a)
            res = solve_helmholtz_diffraction(
                mesh, k, incident_angle=0.0, panel_nodes=12, chief_points="auto"
            )
            h_far = assemble_helmholtz_double_layer(
                mesh, k, targets=pts, panel_nodes=12
            )
            s_far = assemble_helmholtz_single_layer(
                mesh, k, targets=pts, panel_nodes=12
            )
            dphiI_dn = (
                1.0j * k * mesh.normals[:, 0] * np.exp(1.0j * k * mesh.centers[:, 0])
            )
            ps = -s_far @ dphiI_dn - h_far @ res.scattered_potential
            rel = np.abs(np.abs(ps) - np.abs(ref)) / np.abs(ref)
            assert float(np.max(rel)) < 2.0e-3, f"panels={panels}, worst={np.max(rel):.2e}"

    def test_double_layer_only_is_wrong(self) -> None:
        """The double-layer-only evaluation (old benchmark) is O(1) wrong."""
        a, ka, panels = 0.1, 1.0, 128
        k = ka / a
        mesh = regular_polygon(panels, a)
        res = solve_helmholtz_diffraction(
            mesh, k, incident_angle=0.0, panel_nodes=12, chief_points="auto"
        )
        r_far = 10.0 * a
        angles = np.array([0.0, math.pi / 2.0, math.pi])
        pts = np.column_stack((r_far * np.cos( angles), r_far * np.sin(angles)))
        h_far = assemble_helmholtz_double_layer(
            mesh, k, targets=pts, panel_nodes=12
        )
        ps_dl_only = h_far @ res.scattered_potential
        ref = _hankel_even(ka, k * r_far, angles)
        rel = np.abs(np.abs(ps_dl_only) - np.abs(ref)) / np.abs(ref)
        # The old evaluation is wrong by ~60-97% at the graded angles.
        assert float(np.max(rel)) > 0.5
