#!/usr/bin/env python3
"""Four independent recomputation routes for the Hulme (1982) floating-hemisphere
radiation reference (added mass A11 surge / A33 heave, dimensionless).

Why four routes
---------------
The case-pool anchor ``BEM-HULME-HEMISPHERE`` trusts the in-repo semi-analytical
reference ``tensorbem.analytic.hulme_hemisphere_radiation`` (a Galerkin
projection of Hulme's wave-free spherical multipole expansion).  Before a
full-band BEM verdict is graded against it, the reference *values* must be
shown to be numerically trustworthy, i.e. reproducible by independent
computations.  This module provides four routes that differ in at least one
numerical ingredient each:

R1  in-repo ``hulme_hemisphere_radiation``, 144 terms, 288-pt Gauss-Legendre.
    (the standard case-pool reference)
R2  in-repo ``hulme_hemisphere_radiation``, 288 terms, 576-pt Gauss-Legendre.
    (truncation-convergence route: same code, doubled series + quadrature)
R3  independent implementation of the *same* Hulme projection:
      * associated Legendre functions via ``scipy.special.lpmv`` (a different
        algorithm from the in-repo three-term recurrence),
      * the wave-function imaginary part via ``scipy.special.jv`` (different
        from the in-repo Miller-recurrence Bessel),
      * an independent 256-pt Gauss-Legendre projection quadrature,
      * an independently assembled and solved linear system.
    The real wave integral ``F(X, Y)`` and its first derivatives are taken from
    the shared, audited kernel ``tensorbem.free_surface3d.wave_function_3d``
    (the same kernel the BEM solver itself uses); this is documented, not
    hidden -- the independence of R3 is at the Legendre / quadrature / solve
    level.
R4  surface-integral route: the multipole coefficients from R3's independent
    solve, but the added mass is evaluated by an *explicit* surface integral
    of the reconstructed potential on an independent 512-pt Gauss-Legendre grid
    (a different final-integral evaluation from the in-repo's direct formula).

Normalisation (identical to the case pool, ``a = 1``):
    A11_dimless = A11 / (rho * nabla),  A33_dimless = A33 / (rho * nabla),
    nabla = 2*pi*a^3/3 (exact displaced volume).
Time convention ``exp(-i*omega*t)``; unit velocity amplitude.

Every route returns the four dimensionless coefficients (A11, B11, A33, B33)
so the band study can also report damping, but the T1 gate is on A11/A33.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, lpmv

from tensorbem.free_surface3d import wave_function_3d

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665


@dataclass(frozen=True)
class RouteResult:
    ka: float
    A11: float
    B11: float
    A33: float
    B33: float


def _wave_block(X: np.ndarray, Y: np.ndarray):
    """(W, dW/dX, dW/dY, d2W/dX2, d2W/dXdY) from the shared audited kernel.

    ``W = F + i*pi*exp(-Y)*J0(X)``; the real wave integral ``F`` and its first
    derivatives come from ``wave_function_3d``; the imaginary part and the
    second derivatives use the exact algebraic identities

        W_yy = W + 1/D + Y/D^3,   W_xx = -W_yy - W_x / X,   W_xy = -W_x + X/D^3,

    with ``D = hypot(X, Y)`` (verified against finite differences).
    """
    f, fx, fy = wave_function_3d(X, Y)
    D = np.hypot(X, Y)
    eY = np.exp(-Y)
    W = f + 1j * math.pi * eY * jv(0, X)
    wx = fx - 1j * math.pi * eY * jv(1, X)
    wy = fy - 1j * math.pi * eY * jv(0, X)
    wyy = W + 1.0 / D + Y / D**3
    wxx = -wyy - wx / np.maximum(X, 1.0e-30)
    wxy = -wx + X / D**3
    return W, wx, wy, wxx, wxy


def _legendre_table(mu: np.ndarray, m: int, max_degree: int) -> np.ndarray:
    """Associated Legendre ``P_k^m(mu)`` (Condon-Shortley) for k = 0..max_degree."""
    out = np.zeros((int(max_degree) + 1, mu.size), dtype=float)
    for k in range(int(max_degree) + 1):
        if k < m:
            continue
        out[k] = lpmv(m, k, mu)
    return out


def _independent_projection(ka: float, m_max: int, q_order: int) -> Dict[str, np.ndarray]:
    """R3 core: assemble + solve Hulme's Galerkin system with scipy Legendre.

    Returns the heave/surge coefficient vectors and the surface basis needed by
    R4 to reconstruct the potential.
    """
    k_a = float(ka)
    nodes, weights = leggauss(q_order)
    mu = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    s = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))

    X = k_a * s
    Y = k_a * mu
    W, wx, wy, wxx, wxy = _wave_block(X, Y)

    # --- heave (m = 0): P_k(mu) ---
    plm0 = _legendre_table(mu, 0, 2 * m_max + 3)
    phi0 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    dphi0 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    phi0[0] = 2.0 + 2.0 * k_a * W
    dphi0[0] = -2.0 + 2.0 * (k_a**2) * (s * wx + mu * wy)
    for n in range(1, m_max + 1):
        phi0[n] = plm0[2 * n] + (k_a / (2.0 * n)) * plm0[2 * n - 1]
        dphi0[n] = -(2 * n + 1) * plm0[2 * n] - k_a * plm0[2 * n - 1]
    target0 = -mu
    test0 = plm0[1 : 2 * m_max + 2 : 2]
    c_heave = np.linalg.solve((test0 * w[None, :]) @ dphi0.T,
                              (test0 * w[None, :]) @ target0)

    # --- surge (m = 1): in-repo table = -P_k^1(mu) (Condon-Shortley removed) ---
    plm1 = -_legendre_table(mu, 1, 2 * m_max + 3)
    phi1 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    dphi1 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    phi1[0] = 2.0 * s - 2.0 * (k_a**2) * wx
    dphi1[0] = -4.0 * s - 2.0 * (k_a**3) * (s * wxx + mu * wxy)
    for n in range(1, m_max + 1):
        phi1[n] = plm1[2 * n + 1] + (k_a / (2.0 * n)) * plm1[2 * n]
        dphi1[n] = (
            -(2 * n + 2) * plm1[2 * n + 1]
            - (k_a * (2 * n + 1) / (2.0 * n)) * plm1[2 * n]
        )
    target1 = s
    test1 = plm1[1 : 2 * m_max + 2 : 2]
    c_surge = np.linalg.solve((test1 * w[None, :]) @ dphi1.T,
                              (test1 * w[None, :]) @ target1)

    return {
        "mu": mu, "w": w, "s": s,
        "phi0": phi0, "phi1": phi1,
        "c_heave": c_heave, "c_surge": c_surge,
    }


def _coeffs_to_dimless(ka: float, c_heave: np.ndarray, c_surge: np.ndarray,
                       phi0: np.ndarray, phi1: np.ndarray,
                       mu: np.ndarray, w: np.ndarray, s: np.ndarray) -> RouteResult:
    """In-repo-style direct formula (Galerkin quadrature) for the coefficients."""
    phi_heave = c_heave @ phi0
    phi_surge = c_surge @ phi1
    heave_dimless = -3.0 * np.sum(w * phi_heave * (-mu))
    surge_dimless = -1.5 * np.sum(w * phi_surge * s)
    return RouteResult(
        ka=float(ka),
        A11=float(surge_dimless.real),
        B11=float(surge_dimless.imag),
        A33=float(heave_dimless.real),
        B33=float(heave_dimless.imag),
    )


def route_r1(ka: float) -> RouteResult:
    from tensorbem.analytic import hulme_hemisphere_radiation
    r = hulme_hemisphere_radiation(
        ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY,
        n_terms=144, quad_order=288,
    )
    return RouteResult(ka=float(ka), A11=r.surge_added_mass_dimless,
                       B11=r.surge_damping_dimless,
                       A33=r.heave_added_mass_dimless,
                       B33=r.heave_damping_dimless)


def route_r2(ka: float) -> RouteResult:
    from tensorbem.analytic import hulme_hemisphere_radiation
    r = hulme_hemisphere_radiation(
        ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY,
        n_terms=288, quad_order=576,
    )
    return RouteResult(ka=float(ka), A11=r.surge_added_mass_dimless,
                       B11=r.surge_damping_dimless,
                       A33=r.heave_added_mass_dimless,
                       B33=r.heave_damping_dimless)


def route_r3(ka: float, m_max: int = 144, q_order: int = 256) -> RouteResult:
    sol = _independent_projection(ka, m_max, q_order)
    return _coeffs_to_dimless(
        ka, sol["c_heave"], sol["c_surge"], sol["phi0"], sol["phi1"],
        sol["mu"], sol["w"], sol["s"],
    )


def route_r4(ka: float, m_max: int = 144, q_order: int = 256,
             int_order: int = 512) -> RouteResult:
    """R4: R3 coefficients, added mass via an explicit surface integral on an
    independent ``int_order``-point Gauss-Legendre grid.

    A33_dimless = -(3/(2*pi*a^3)) Re int_S phi_heave n_z dS,  n_z = -mu
    A11_dimless = -(3/(2*pi*a^3)) Re int_S phi_surge n_x dS,  n_x = s cos(phi)
      -> 2*pi*a^2 int_0^1 phi_heave(-mu) dmu  and  pi*a^2 int_0^1 phi_surge s dmu
    (a = 1).  This is the *same physics* as the in-repo direct formula but the
    integral is evaluated on a different, finer node set.
    """
    sol = _independent_projection(ka, m_max, q_order)
    nodes, weights = leggauss(int_order)
    mu = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    s = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    X = ka * s
    Y = ka * mu
    W, wx, wy, wxx, wxy = _wave_block(X, Y)

    plm0 = _legendre_table(mu, 0, 2 * m_max + 3)
    phi0 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    phi0[0] = 2.0 + 2.0 * ka * W
    for n in range(1, m_max + 1):
        phi0[n] = plm0[2 * n] + (ka / (2.0 * n)) * plm0[2 * n - 1]
    phi_heave = sol["c_heave"] @ phi0

    plm1 = -_legendre_table(mu, 1, 2 * m_max + 3)
    phi1 = np.zeros((m_max + 1, mu.size), dtype=np.complex128)
    phi1[0] = 2.0 * s - 2.0 * (ka**2) * wx
    for n in range(1, m_max + 1):
        phi1[n] = plm1[2 * n + 1] + (ka / (2.0 * n)) * plm1[2 * n]
    phi_surge = sol["c_surge"] @ phi1

    # explicit surface integrals (a = 1): int_S phi n_z dS = 2*pi int phi(-mu) dmu
    I_heave = 2.0 * math.pi * np.sum(w * phi_heave * (-mu))
    I_surge = math.pi * np.sum(w * phi_surge * s)
    a33 = -(3.0 / (2.0 * math.pi)) * I_heave.real
    b33 = -(3.0 / (2.0 * math.pi)) * I_heave.imag
    a11 = -(3.0 / (2.0 * math.pi)) * I_surge.real
    b11 = -(3.0 / (2.0 * math.pi)) * I_surge.imag
    return RouteResult(ka=float(ka), A11=a11, B11=b11, A33=a33, B33=b33)


ROUTES = ("R1", "R2", "R3", "R4")


def all_routes(ka: float) -> Dict[str, RouteResult]:
    return {
        "R1": route_r1(ka),
        "R2": route_r2(ka),
        "R3": route_r3(ka),
        "R4": route_r4(ka),
    }


if __name__ == "__main__":
    import sys
    for ka in (float(x) for x in sys.argv[1:]):
        res = all_routes(ka)
        print(f"ka={ka:.3f}")
        for name in ROUTES:
            r = res[name]
            print(f"  {name}: A11={r.A11:.8f} B11={r.B11:.8f} "
                  f"A33={r.A33:.8f} B33={r.B33:.8f}")
