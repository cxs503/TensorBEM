"""Exact multiple-scattering solution for two vertical bottom-mounted cylinders.

Case: two identical circular cylinders of radius ``a``, centres on the x-axis at
``x = -d/2`` (upstream) and ``x = +d/2`` (downstream), bottom-mounted and
surface-piercing in deep water, in a regular beam wave travelling in +x.

Because the cylinders are vertical and full-depth, the 3-D potential separates:
with the time factor ``exp(-i omega t)`` and deep-water wavenumber ``k =
omega**2 / g``,

    phi(x, y, z, t) = Re[ (-i g A / omega) exp(k z) u(x, y) exp(-i omega t) ],

where ``u -> exp(i k x)`` at infinity and ``du/dn = 0`` on both cylinders.  The
2-D function ``u`` solves the exterior Helmholtz equation with Neumann data;
it is expanded in cylindrical harmonics about each centre (Fourier-Bessel /
multipole method, MacCamy & Fuchs 1954; Spring & Monkmeyer 1974):

    u = exp(i k x) + sum_j sum_n B_n^(j) H_n^(1)(k r_j) exp(i n theta_j).

Boundary condition on cylinder ``j`` at ``r_j = a``:

    k H_n^(1)'(k a) B_n^(j)
      + k J_n'(k a) sum_{l != j} sum_m T^(l->j)_{m n} B_m^(l)
      = -k exp(i k x_j) i^n J_n'(k a),

with the Graf addition theorem (``D = c_l - c_j = R exp(i alpha)``,
``r_l = r_j - D``)

    T^(l->j)_{m n} = (-1)^(m+n) H_{m-n}^(1)(k R) exp(i (m-n) alpha),

which translates ``H_m(k r_l) exp(i m theta_l)`` into
``sum_n T_{m n} J_n(k r_j) exp(i n theta_j)``.  The load phasor on cylinder
``j`` follows from the linearised pressure ``p = i omega rho phi`` integrated
over the submerged wall:

    F_x^(j) = -i omega rho int_S phi_tot n_x dS
            = -(rho g A a / (k a)) int_0^{2 pi} u(a, theta) cos(theta) d theta,

so ``F_x / (rho g A a) = -(1/(ka)) * pi * (U_1 + U_-1)`` with ``U_n`` the
Fourier coefficients of ``u`` on the cylinder.  In the isolated-cylinder limit
this gives ``4 / H_1^(1)'(ka)``, i.e. the MacCamy-Fuchs load.

Reference values (ka = 1, d/a = 3, M = 36 harmonics; converged to < 1e-13
against M = 24 and M = 30):

    upstream   (x = -d/2): -3.801594803464 - 3.551559684725 i, |F| = 5.202470494
    downstream (x = +d/2): +2.473299177226 + 2.822531555806 i, |F| = 3.752851343

Phase convention: ``exp(-i omega t)``; the phasors carry the incident-wave phase
``exp(i k x_j)`` at each cylinder centre.
"""

from __future__ import annotations

import cmath
import math
from typing import Any

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

DEFAULT_KA = 1.0
DEFAULT_D_OVER_A = 3.0
DEFAULT_RADIUS = 1.0
DEFAULT_AMPLITUDE = 1.0
DEFAULT_DENSITY = 1025.0
DEFAULT_GRAVITY = 9.80665
DEFAULT_TERMS = 36

__all__ = [
    "multiple_scattering_solution",
    "field_on_grid",
    "reference_dimensionless_forces",
]


def _as_terms(terms: int) -> int:
    if isinstance(terms, (bool, np.bool_)) or not isinstance(terms, (int, np.integer)):
        raise TypeError("terms must be an integer")
    m_max = int(terms)
    if m_max < 8:
        raise ValueError("terms must be >= 8")
    return m_max


def multiple_scattering_solution(
    ka: float = DEFAULT_KA,
    d_over_a: float = DEFAULT_D_OVER_A,
    *,
    terms: int = DEFAULT_TERMS,
    radius: float = DEFAULT_RADIUS,
    amplitude: float = DEFAULT_AMPLITUDE,
    density: float = DEFAULT_DENSITY,
    gravity: float = DEFAULT_GRAVITY,
) -> dict[str, Any]:
    """Solve the coupled Fourier-Bessel system and return both cylinder loads.

    Parameters follow the benchmark case: ``ka`` is ``k * a``, ``d_over_a`` the
    centre spacing in radii, ``terms`` the truncation ``M`` (harmonics
    ``n = -M .. M``).  The returned dictionary holds the dimensionless complex
    load ``F_x / (rho g A a)`` for the upstream (``x = -d/2``) and downstream
    (``x = +d/2``) cylinder together with the harmonic coefficients, so the
    same solve can be used for field plots.
    """
    k_a = float(ka)
    spacing = float(d_over_a)
    a = float(radius)
    if not math.isfinite(k_a) or k_a <= 0.0:
        raise ValueError("ka must be positive and finite")
    if not math.isfinite(spacing) or spacing <= 2.0:
        raise ValueError("d_over_a must be finite and > 2 (non-overlapping cylinders)")
    if not (a > 0.0 and amplitude > 0.0 and density > 0.0 and gravity > 0.0):
        raise ValueError("radius, amplitude, density and gravity must be positive")
    m_max = _as_terms(terms)
    k = k_a / a
    d = spacing * a
    centres = (complex(-0.5 * d, 0.0), complex(0.5 * d, 0.0))
    ns = np.arange(-m_max, m_max + 1)
    n_count = ns.size

    # Graf translation matrices T[(l, j)]: rows m (source order on l),
    # columns n (target order on j).
    trans: dict[tuple[int, int], np.ndarray] = {}
    for j in range(2):
        for l in range(2):
            if l == j:
                continue
            offset = centres[l] - centres[j]
            big_r = abs(offset)
            alpha = cmath.phase(offset)
            if big_r <= 2.0 * a:
                raise ValueError("cylinders overlap: translation invalid")
            dm = ns[:, None] - ns[None, :]          # m - n
            sign = np.where((ns[:, None] + ns[None, :]) % 2 == 0, 1.0, -1.0)
            trans[(l, j)] = (
                sign
                * hankel1(dm, k * big_r)
                * np.exp(1j * dm * alpha)
            )

    j_prime = jvp(ns, k_a)
    h_prime = h1vp(ns, k_a)

    matrix = np.zeros((2 * n_count, 2 * n_count), dtype=np.complex128)
    rhs = np.zeros(2 * n_count, dtype=np.complex128)
    for j in range(2):
        row = slice(j * n_count, (j + 1) * n_count)
        matrix[row, row] = np.diag(k * h_prime)
        for l in range(2):
            if l == j:
                continue
            # contribution of B^(l): k J_n'(ka) * sum_m T_{m n} B_m^(l)
            matrix[row, l * n_count:(l + 1) * n_count] = (k * j_prime)[:, None] * trans[(l, j)].T
        rhs[row] = -k * cmath.exp(1j * k * centres[j].real) * (1j ** ns) * j_prime

    coefficients = np.linalg.solve(matrix, rhs)
    per_body = [coefficients[:n_count], coefficients[n_count:]]

    force_dimless: list[complex] = []
    for j in range(2):
        u_fourier = {}
        for n in (1, -1):
            idx = int(np.nonzero(ns == n)[0][0])
            value = cmath.exp(1j * k * centres[j].real) * (1j ** n) * jv(n, k_a)
            value += per_body[j][idx] * hankel1(n, k_a)
            for l in range(2):
                if l == j:
                    continue
                value += trans[(l, j)][:, idx] @ per_body[l] * jv(n, k_a)
            u_fourier[n] = value
        force_dimless.append(-(math.pi / k_a) * (u_fourier[1] + u_fourier[-1]))

    def _report(value: complex) -> dict[str, float]:
        return {
            "real": float(value.real),
            "imag": float(value.imag),
            "modulus": float(abs(value)),
            "phase_deg": float(math.degrees(cmath.phase(value))),
        }

    return {
        "ka": k_a,
        "d_over_a": spacing,
        "terms": m_max,
        "k": k,
        "radius": a,
        "centre_separation": d,
        "centres": [[c.real, c.imag] for c in centres],
        "orders": ns.tolist(),
        "coefficients": [per_body[0].tolist(), per_body[1].tolist()],
        "upstream_dimensionless": _report(force_dimless[0]),
        "downstream_dimensionless": _report(force_dimless[1]),
        "upstream_complex": complex(force_dimless[0]),
        "downstream_complex": complex(force_dimless[1]),
        "omega": math.sqrt(gravity * k),
        "scale": density * gravity * amplitude * a,
    }


def reference_dimensionless_forces(
    ka: float = DEFAULT_KA,
    d_over_a: float = DEFAULT_D_OVER_A,
    *,
    terms: int = DEFAULT_TERMS,
    radius: float = DEFAULT_RADIUS,
) -> dict[str, Any]:
    """Lightweight wrapper returning only the dimensionless phasors."""
    sol = multiple_scattering_solution(ka, d_over_a, terms=terms, radius=radius)
    return {
        "upstream": sol["upstream_complex"],
        "downstream": sol["downstream_complex"],
        "upstream_report": sol["upstream_dimensionless"],
        "downstream_report": sol["downstream_dimensionless"],
        "terms": sol["terms"],
    }


def field_on_grid(
    x: np.ndarray,
    y: np.ndarray,
    solution: dict[str, Any],
) -> np.ndarray:
    """Evaluate the complex 2-D potential factor ``u(x, y)`` of a solved case.

    ``u`` is normalised so that ``phi = (-i g A / omega) exp(k z) u``; the
    free-surface wave elevation phasor is proportional to ``u`` itself.  Points
    inside a cylinder are returned as ``nan``.
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    if xs.shape != ys.shape:
        raise ValueError("x and y must have the same shape")
    k = float(solution["k"])
    a = float(solution["radius"])
    ns = np.asarray(solution["orders"], dtype=int)
    centres = [complex(c[0], c[1]) for c in solution["centres"]]
    coeffs = [np.asarray(c, dtype=np.complex128) for c in solution["coefficients"]]
    flat_x = xs.ravel()
    flat_y = ys.ravel()
    u = np.exp(1j * k * flat_x).astype(np.complex128)
    for centre, coeff in zip(centres, coeffs):
        dx = flat_x - centre.real
        dy = flat_y - centre.imag
        r = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        kr = k * r
        for n, b_n in zip(ns, coeff):
            if b_n == 0.0:
                continue
            u += b_n * hankel1(n, kr) * np.exp(1j * n * theta)
        inside = r < a
        u[inside] = np.nan
    return u.reshape(xs.shape)
