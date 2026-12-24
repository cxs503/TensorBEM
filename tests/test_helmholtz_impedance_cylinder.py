"""Regression test: 2-D impedance (mixed BC) cylinder acoustic scattering.

Verifies the TensorBEM Helmholtz impedance-BC solver
(:func:`tensorbem.helmholtz.solve_helmholtz_impedance`) and its far-field
representation formula
(:func:`tensorbem.helmholtz.helmholtz_impedance_far_field`) against the exact
Hankel-series solution for a circular cylinder with specific-impedance
boundary condition  dp/dn + i*eta*k*p = 0  (applied to the TOTAL field),
excited by a plane wave incident along +x (incident_angle = 0).

Exact solution (derived from the BC on the total field, Morse & Ingard 1968
Ch. 9 impedance BC):

    A_n = -i^n [J_n'(ka) + i*eta*ka*J_n(ka)]
            / [H_n^(1)'(ka) + i*eta*ka*H_n^(1)(ka)]
    p_s(r, theta) = sum_{n} A_n H_n^(1)(kr) exp(i n theta)

This test guards three sign/convention bugs that were fixed in m34979:

  1. BIE sign: the direct total-potential BIE is
         (1/2 I - H_k - i*eta*k*S_k) phi = phi_I
     (a ``+i*eta*k*S_k`` sign gives ~118% boundary error).
  2. Far-field representation formula:
         phi_S(x) = H_k(x) @ phi_S - S_k(x) @ dphi_S/dn
  3. Scattered normal derivative from the BC on the TOTAL field:
         dphi_S/dn = -i*eta*k*(phi_S + phi_I) - dphi_I/dn

The far field is compared as a *complex* quantity (not just its magnitude) so
that a global sign flip is caught.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import jv, hankel1

from tensorbem import (
    regular_polygon,
    solve_helmholtz_impedance,
    helmholtz_impedance_far_field,
)


def _jn_prime(n: int, x: float) -> float:
    return 0.5 * (jv(n - 1, x) - jv(n + 1, x))


def _hn1_prime(n: int, x: float) -> complex:
    return 0.5 * (hankel1(n - 1, x) - hankel1(n + 1, x))


def _exact_scattered(
    ka: float, eta: float, kr: float, theta: float, n_max: int = 80
) -> complex:
    """Exact scattered pressure, +x incident, total-field impedance BC."""
    total = 0j
    for n in range(-n_max, n_max + 1):
        an = (
            (-1j ** n)
            * (_jn_prime(n, ka) + 1j * eta * ka * jv(n, ka))
            / (_hn1_prime(n, ka) + 1j * eta * ka * hankel1(n, ka))
        )
        total += an * hankel1(n, kr) * np.exp(1j * n * theta)
    return total


def _exact_total_boundary(
    ka: float, eta: float, theta: float, n_max: int = 80
) -> complex:
    """Exact TOTAL potential on r=a (incident + scattered)."""
    total = 0j
    for n in range(-n_max, n_max + 1):
        an = (
            (-1j ** n)
            * (_jn_prime(n, ka) + 1j * eta * ka * jv(n, ka))
            / (_hn1_prime(n, ka) + 1j * eta * ka * hankel1(n, ka))
        )
        total += (
            (1j ** n) * jv(n, ka) + an * hankel1(n, ka)
        ) * np.exp(1j * n * theta)
    return total


class TestImpedanceCylinder:
    def test_boundary_total_potential_matches_exact(self) -> None:
        """The BIE (with the -i*eta*k*S_k sign) reproduces the exact boundary field."""
        a, ka, eta, panels = 0.1, 1.0, 0.5, 128
        k = ka / a
        mesh = regular_polygon(panels, a)
        res = solve_helmholtz_impedance(
            mesh, k, eta, incident_angle=0.0, panel_nodes=12, chief_points="auto"
        )
        theta_c = np.arctan2(mesh.centers[:, 1], mesh.centers[:, 0])
        phi_exact = np.array([_exact_total_boundary(ka, eta, th) for th in theta_c])
        rel = np.max(np.abs(res.total_potential - phi_exact)) / np.max(
            np.abs(phi_exact)
        )
        assert rel < 5.0e-2, f"boundary rel err {rel:.3e} too large"

    def test_far_field_complex_matches_hankel(self) -> None:
        """Far-field scattered pressure (complex) matches the exact Hankel series."""
        a, ka, eta, panels = 0.1, 1.0, 0.5, 128
        k = ka / a
        r_far = 10.0 * a
        angles_deg = [0, 90, 180]
        angles = np.array([math.radians(d) for d in angles_deg])
        pts = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))

        mesh = regular_polygon(panels, a)
        res = solve_helmholtz_impedance(
            mesh, k, eta, incident_angle=0.0, panel_nodes=12, chief_points="auto"
        )
        ps_bem = helmholtz_impedance_far_field(mesh, res, pts, panel_nodes=12)
        ps_exact = np.array(
            [_exact_scattered(ka, eta, k * r_far, th) for th in angles]
        )
        # Complex comparison (catches a global sign flip).
        rel = np.abs(ps_bem - ps_exact) / np.abs(ps_exact)
        assert float(np.max(rel)) < 2.0e-2, (
            f"far-field complex rel err {np.max(rel):.3e} exceeds 2%"
        )

    def test_far_field_magnitude_matches_hankel(self) -> None:
        """Far-field |p_s| matches the exact Hankel series at the graded angles."""
        a, ka, eta, panels = 0.1, 1.0, 0.5, 256
        k = ka / a
        r_far = 10.0 * a
        angles_deg = [0, 90, 180]
        angles = np.array([math.radians(d) for d in angles_deg])
        pts = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))

        mesh = regular_polygon(panels, a)
        res = solve_helmholtz_impedance(
            mesh, k, eta, incident_angle=0.0, panel_nodes=12, chief_points="auto"
        )
        ps_bem = helmholtz_impedance_far_field(mesh, res, pts, panel_nodes=12)
        ps_exact = np.array(
            [_exact_scattered(ka, eta, k * r_far, th) for th in angles]
        )
        rel = np.abs(np.abs(ps_bem) - np.abs(ps_exact)) / np.abs(ps_exact)
        assert float(np.max(rel)) < 2.0e-2, (
            f"far-field magnitude rel err {np.max(rel):.3e} exceeds 2%"
        )

    def test_neumann_limit_reduces_to_rigid_cylinder(self) -> None:
        """eta -> 0 must reproduce the rigid (Neumann) cylinder far field."""
        a, ka, panels = 0.1, 1.0, 128
        k = ka / a
        r_far = 10.0 * a
        angles = np.array([0.0, math.pi / 2.0, math.pi])
        pts = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))

        from scipy.special import jvp, yvp, yv

        n_terms = 60
        an = np.array(
            [
                -1j**n * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka))
                for n in range(n_terms + 1)
            ]
        )
        # H_n^(1) = J_n + i Y_n
        hn = np.array([jv(n, k * r_far) + 1j * yv(n, k * r_far) for n in range(n_terms + 1)])
        ns = np.arange(1, n_terms + 1)
        ref = an[0] * hn[0] + 2.0 * np.sum(
            an[1:, None] * hn[1:, None] * np.cos(ns[:, None] * angles[None, :]),
            axis=0,
        )

        mesh = regular_polygon(panels, a)
        res = solve_helmholtz_impedance(
            mesh, k, 0.0, incident_angle=0.0, panel_nodes=12, chief_points="auto"
        )
        ps_bem = helmholtz_impedance_far_field(mesh, res, pts, panel_nodes=12)
        rel = np.abs(ps_bem - ref) / np.abs(ref)
        assert float(np.max(rel)) < 2.0e-2, (
            f"Neumann-limit complex rel err {np.max(rel):.3e} exceeds 2%"
        )
