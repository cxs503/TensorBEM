"""Boussinesq half-space BEM for axisymmetric contact problems.

Why this module exists
----------------------
TensorBEM had no elastic-half-space contact capability.  The rigid flat
circular punch on an elastic half-space is the canonical anchor
``CASE-BEM-FLAT-PUNCH-HALFSPACE``: a rigid disk of radius ``a`` pressed
into a traction-free half-space with penetration ``δ``.  The Boussinesq
solution gives the pressure distribution

    p(r) = E* * δ / (π * sqrt(a² - r²))    for r < a

and the total load

    P = 2 * E* * a * δ

where ``E* = E / (1 - ν²)`` is the plane-strain modulus.

Formulation
-----------
The half-space surface is discretised into ``N`` axisymmetric ring elements.
Each ring element ``j`` at mean radius ``ξ_j`` with width ``Δξ_j`` carries a
uniform pressure ``p_j``.  The vertical displacement at collocation point
``r_i`` (taken at the centre of element ``i``) from ring element ``j`` is

    w_ij = p_j * (1-ν²) / (π * E) * I(r_i, ξ_j, Δξ_j)

where ``I(r, ξ, Δξ)`` is the ring-element influence factor:

    I(r, ξ, Δξ) = ∫_{ξ-Δξ/2}^{ξ+Δξ/2} ξ' dξ' ∫₀²π dθ / sqrt(r² + ξ'² - 2rξ' cos θ)

For ``r ≠ ξ`` (off-diagonal) the inner integral has a closed form:

    ∫₀²π dθ / sqrt(r² + ξ'² - 2rξ' cos θ) = 4 * K(k) / (r + ξ')

where ``k² = 4rξ' / (r + ξ')²`` and ``K`` is the complete elliptic integral
of the first kind.  The outer integral is then evaluated numerically.

For ``r = ξ`` (diagonal) the integrand diverges logarithmically at ``ξ' = r``.
The integral is evaluated by splitting at ``ξ' = r`` and using the elliptic
integral formula on each side.

For the rigid punch the displacement is uniform: ``w(r) = δ`` for ``r < a``.
This gives the linear system

    Σ_j A_ij p_j = δ    for i = 0 .. N-1

with ``A_ij = (1-ν²)/(π*E) * I(r_i, ξ_j, Δξ_j)``.

The total load is ``P = Σ_j p_j * 2π ξ_j * Δξ_j`` (area integral of pressure).

The exact pressure profile ``p(r) ∝ 1/sqrt(a²-r²)`` has a square-root
singularity at the edge; the constant-pressure discretisation converges
algebraically (O(h)) to the exact load.

Units are SI throughout (m, Pa, N).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import ellipk
from scipy.integrate import quad

__all__ = [
    "analytical_load",
    "analytical_pressure",
    "BoussinesqHalfSpaceResult",
    "solve_flat_punch",
    "solve_cone_punch",
    "convergence_study",
    "ring_element_influence",
]

FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Closed-form reference (never used by the solver)
# ---------------------------------------------------------------------------

def analytical_load(E: float, nu: float, a: float, delta: float) -> float:
    """Total load for a rigid flat circular punch on an elastic half-space.

    Boussinesq (1885); Johnson, *Contact Mechanics* (1985), Sec 3.3:

        P = 2 * E* * a * δ,   E* = E / (1 - ν²)
    """
    E_star = E / (1.0 - nu ** 2)
    return 2.0 * E_star * a * delta


def analytical_pressure(r: FloatArray, a: float, E: float, nu: float, delta: float) -> FloatArray:
    """Pressure distribution under a rigid flat circular punch.

    ``p(r) = E* * δ / (π * sqrt(a² - r²))`` for ``|r| < a``.
    """
    r = np.asarray(r, dtype=float)
    E_star = E / (1.0 - nu ** 2)
    inside = np.abs(r) < a
    result = np.zeros_like(r)
    result[inside] = E_star * delta / (math.pi * np.sqrt(np.clip(a ** 2 - r[inside] ** 2, 1e-30, None)))
    return result


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoussinesqHalfSpaceResult:
    """Result of a flat-punch half-space solve."""

    n_elements: int
    radius: float
    penetration: float
    young_modulus: float
    poisson_ratio: float
    e_star: float
    load_got: float
    load_ref: float
    error_pct: float
    pressure_r: FloatArray
    pressure_got: FloatArray
    pressure_ref: FloatArray
    element_edges: FloatArray
    element_centers: FloatArray
    condition_number: float
    residual_l2: float


# ---------------------------------------------------------------------------
# Ring-element influence function
# ---------------------------------------------------------------------------

def _elliptic_theta_integral(r: float, xi_prime: float) -> float:
    """Inner integral: ∫₀²π dθ / sqrt(r² + ξ'² - 2rξ' cos θ).

    Closed form: 4 * K(k) / (r + ξ') where k² = 4rξ' / (r + ξ')².
    """
    r_plus_xip = r + xi_prime
    if r_plus_xip < 1e-30:
        return 0.0
    k2 = 4.0 * r * xi_prime / (r_plus_xip ** 2)
    k2 = min(max(k2, 0.0), 1.0 - 1e-15)
    K = ellipk(k2)
    return 4.0 * K / r_plus_xip


def ring_element_influence(r: float, xi: float, dxi: float) -> float:
    """Ring-element influence factor I(r, ξ, Δξ).

    Computes the dimensionless influence factor for a ring element at mean
    radius ``ξ`` with width ``Δξ`` and uniform pressure, evaluated at radius
    ``r``:

        I(r, ξ, Δξ) = ∫_{ξ-Δξ/2}^{ξ+Δξ/2} ξ' dξ' ∫₀²π dθ / sqrt(r² + ξ'² - 2rξ' cos θ)

    For ``r ≠ ξ`` (off-diagonal) the inner integral has a closed form in
    terms of the complete elliptic integral of the first kind, and the outer
    integral is evaluated numerically.

    For ``r = ξ`` (diagonal) the integrand diverges logarithmically at
    ``ξ' = r``.  The integral is evaluated by splitting at ``ξ' = r`` and
    integrating each side separately.

    Parameters
    ----------
    r : float
        Observation radius (m).
    xi : float
        Ring element mean radius (m).
    dxi : float
        Ring element width (m).

    Returns
    -------
    float
        Dimensionless influence factor (units of m²).
    """
    r = float(r)
    xi = float(xi)
    dxi = float(dxi)

    if r < 0 or xi < 0 or dxi <= 0:
        raise ValueError("r, xi must be non-negative; dxi must be positive")

    a_inner = max(xi - dxi / 2.0, 0.0)
    a_outer = xi + dxi / 2.0

    # For off-diagonal terms (r not in [a_inner, a_outer]), use narrow-ring
    # approximation: I ≈ ξ * Δξ * 4 * K(k) / (r + ξ)
    if r < a_inner - 1e-14 * xi or r > a_outer + 1e-14 * xi:
        k2 = 4.0 * r * xi / ((r + xi) ** 2)
        k2 = min(max(k2, 0.0), 1.0 - 1e-15)
        K = ellipk(k2)
        return xi * dxi * 4.0 * K / (r + xi)

    # For diagonal or near-diagonal terms, split the integral at r
    # and integrate each side using the elliptic integral formula.
    def integrand(xi_prime):
        return xi_prime * _elliptic_theta_integral(r, xi_prime)

    # Split at r to handle the logarithmic singularity
    split_point = r
    if split_point <= a_inner:
        # r is to the left of the element: use narrow-ring approximation
        k2 = 4.0 * r * xi / ((r + xi) ** 2)
        k2 = min(max(k2, 0.0), 1.0 - 1e-15)
        K = ellipk(k2)
        return xi * dxi * 4.0 * K / (r + xi)
    elif split_point >= a_outer:
        # r is to the right of the element: use narrow-ring approximation
        k2 = 4.0 * r * xi / ((r + xi) ** 2)
        k2 = min(max(k2, 0.0), 1.0 - 1e-15)
        K = ellipk(k2)
        return xi * dxi * 4.0 * K / (r + xi)
    else:
        # r is inside the element: split and integrate each side
        eps = 1e-12 * max(xi, 1e-10)  # Small offset to avoid singularity
        result_left, _ = quad(integrand, a_inner, split_point - eps, limit=500, epsabs=1e-10, epsrel=1e-10)
        result_right, _ = quad(integrand, split_point + eps, a_outer, limit=500, epsabs=1e-10, epsrel=1e-10)
        return result_left + result_right


# ---------------------------------------------------------------------------
# Mesh generation (cosine-graded for better edge resolution)
# ---------------------------------------------------------------------------

def _make_ring_mesh(n_elements: int, radius: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Create a cosine-graded ring mesh on [0, a].

    Returns (edges, centers, widths).
    """
    # Cosine grading: concentrate elements near the edge r=a
    t = np.linspace(0, 1, n_elements + 1)
    # Map t ∈ [0,1] to r ∈ [0,a] with cosine grading
    r_edges = radius * np.sin(np.pi * t / 2.0)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_widths = np.diff(r_edges)
    return r_edges, r_centers, r_widths


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve_flat_punch(
    E: float,
    nu: float,
    a: float,
    delta: float,
    n_elements: int = 100,
) -> BoussinesqHalfSpaceResult:
    """Solve the rigid flat circular punch on elastic half-space.

    Parameters
    ----------
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio.
    a : float
        Punch radius (m).
    delta : float
        Penetration (m).
    n_elements : int
        Number of ring elements.

    Returns
    -------
    BoussinesqHalfSpaceResult
    """
    E_star = E / (1.0 - nu ** 2)

    # Generate mesh
    edges, centers, widths = _make_ring_mesh(n_elements, a)

    # Assemble influence matrix A[i,j] = w_ij / p_j
    # w_ij = (1-ν²)/(π*E) * I(r_i, ξ_j, Δξ_j)
    # So A[i,j] = (1-ν²)/(π*E) * I(r_i, ξ_j, Δξ_j)
    # RHS: b[i] = δ (uniform displacement)
    prefactor = (1.0 - nu ** 2) / (math.pi * E)
    A = np.zeros((n_elements, n_elements), dtype=float)
    for i in range(n_elements):
        for j in range(n_elements):
            A[i, j] = prefactor * ring_element_influence(centers[i], centers[j], widths[j])

    # Solve A p = δ
    b = delta * np.ones(n_elements, dtype=float)
    p = np.linalg.solve(A, b)

    # Total load: P = Σ_j p_j * 2π ξ_j * Δξ_j
    load = np.sum(p * 2.0 * math.pi * centers * widths)

    # Reference load
    load_ref = analytical_load(E, nu, a, delta)

    # Pressure profile at element centers
    pressure_ref = analytical_pressure(centers, a, E, nu, delta)

    # Residual
    residual = float(np.linalg.norm(A @ p - b))
    cond = float(np.linalg.cond(A))

    return BoussinesqHalfSpaceResult(
        n_elements=n_elements,
        radius=a,
        penetration=delta,
        young_modulus=E,
        poisson_ratio=nu,
        e_star=E_star,
        load_got=float(load),
        load_ref=float(load_ref),
        error_pct=float(abs(load - load_ref) / load_ref * 100.0),
        pressure_r=centers.copy(),
        pressure_got=p.copy(),
        pressure_ref=pressure_ref,
        element_edges=edges.copy(),
        element_centers=centers.copy(),
        condition_number=cond,
        residual_l2=residual,
    )


def solve_cone_punch(
    E: float,
    nu: float,
    alpha_deg: float,
    delta: float,
    n_elements: int = 100,
) -> BoussinesqHalfSpaceResult:
    """Solve the rigid conical indenter on elastic half-space (Sneddon 1965).

    Parameters
    ----------
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio.
    alpha_deg : float
        Cone half-angle from the indentation axis (degrees).
    delta : float
        Penetration (m).
    n_elements : int
        Number of ring elements.

    Returns
    -------
    BoussinesqHalfSpaceResult
    """
    E_star = E / (1.0 - nu ** 2)
    alpha_rad = math.radians(alpha_deg)
    cot_alpha = 1.0 / math.tan(alpha_rad)

    # Sneddon (1965) contact radius
    a = (2.0 / math.pi) * delta * math.tan(alpha_rad)

    # Generate mesh
    edges, centers, widths = _make_ring_mesh(n_elements, a)

    # Assemble influence matrix A[i,j] = w_ij / p_j
    prefactor = (1.0 - nu ** 2) / (math.pi * E)
    A = np.zeros((n_elements, n_elements), dtype=float)
    for i in range(n_elements):
        for j in range(n_elements):
            A[i, j] = prefactor * ring_element_influence(centers[i], centers[j], widths[j])

    # RHS: b[i] = w(r_i) = δ - r_i * cot(α)
    b = delta - centers * cot_alpha

    # Solve A p = b
    p = np.linalg.solve(A, b)

    # Total load: P = Σ_j p_j * 2π ξ_j * Δξ_j
    load = np.sum(p * 2.0 * math.pi * centers * widths)

    # Reference load: P = (2/π) E* δ² tan(α)
    load_ref = (2.0 / math.pi) * E_star * delta ** 2 * math.tan(alpha_rad)

    # Residual
    residual = float(np.linalg.norm(A @ p - b))
    cond = float(np.linalg.cond(A))

    return BoussinesqHalfSpaceResult(
        n_elements=n_elements,
        radius=a,
        penetration=delta,
        young_modulus=E,
        poisson_ratio=nu,
        e_star=E_star,
        load_got=float(load),
        load_ref=float(load_ref),
        error_pct=float(abs(load - load_ref) / load_ref * 100.0),
        pressure_r=centers.copy(),
        pressure_got=p.copy(),
        pressure_ref=np.zeros_like(centers),  # Not applicable for cone
        element_edges=edges.copy(),
        element_centers=centers.copy(),
        condition_number=cond,
        residual_l2=residual,
    )


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

def convergence_study(
    E: float,
    nu: float,
    a: float,
    delta: float,
    mesh_levels: Sequence[int] | None = None,
) -> list[BoussinesqHalfSpaceResult]:
    """Run a convergence study over mesh levels.

    Default mesh levels: [20, 50, 100, 200, 400].
    """
    if mesh_levels is None:
        mesh_levels = [20, 50, 100, 200, 400]

    results = []
    for n in mesh_levels:
        res = solve_flat_punch(E, nu, a, delta, n_elements=n)
        results.append(res)
    return results
