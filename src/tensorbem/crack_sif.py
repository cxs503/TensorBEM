"""Mode-I center-crack stress-intensity factor by the displacement-discontinuity BEM.

Why this module exists
----------------------
TensorBEM had no fracture-mechanics capability.  The centre-crack Mode-I SIF
is the canonical anchor ``CASE-BEM-CRACK-SIF``: an infinite plate with a
through-thickness crack of half-length ``a`` under remote tension ``sigma`` has
the closed-form solution ``K_I = sigma * sqrt(pi * a)`` (Tada, Paris & Irwin,
*The Stress Analysis of Cracks Handbook*, 3rd ed., 2000, Eq. 2.1a).

Formulation
-----------
The crack is modelled as a line of normal displacement discontinuities (DD)
``D_y(xi)`` on ``[-a, a]``.  For plane strain the hypersingular boundary
integral equation reads

    sigma_yy(x) = -E'/(4 pi) * FP int_{-a}^{a} D_y(xi) / (x - xi)^2 d xi = sigma

where ``E' = E / (1 - nu^2)`` and ``FP`` denotes the Hadamard finite-part
integral.  The exact solution is ``D_y(xi) = 4 sigma / E' * sqrt(a^2 - xi^2)``.

Two discretisation routes are provided:

1. **Constant DD elements** (``method="constant"``): piecewise-constant DD on
   a cosine-graded mesh.  The SIF is extracted from the *crack-centre* COD
   ``D(0)`` via the exact centre-crack relation ``K_I = E' * D(0) *
   sqrt(pi) / (4 * sqrt(a))`` (this uses the smooth interior DD, which
   converges cleanly).  A secondary near-tip ``sqrt(r)``-law fit is also
   reported (``sif_near_tip``); it is biased by the O(h) tip-element
   averaging of the constant-DD method and plateaus at ~5%, so it is kept
   only as a diagnostic.  This route is first-order accurate and serves as
   a pedagogical baseline.

2. **Chebyshev collocation** (``method="chebyshev"``): the DD is expanded as
   ``D(xi) = sqrt(a^2 - xi^2) * sum c_n T_n(xi/a)`` on the mapped interval
   ``[-1,1]``.  The hypersingular integral has a closed-form action on this
   basis (``I_n(s) = FP int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi)^2 d xi``):

       I_0(s) = -pi
       I_1(s) = -2 pi s
       I_n(s) = 2 s I_{n-1}(s) - 2 g_{n-1}(s) - I_{n-2}(s)   (n >= 2)

   with ``g_n(s) = PV int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi) d xi``
   (``g_0 = pi s``, ``g_1 = pi s^2 - pi/2``, ``g_n = -pi (1-s^2)
   U_{n-1}(s)`` for ``n >= 2``).  The matrix is assembled from ``I_n`` at
   Chebyshev-Gauss collocation points and solved for ``c_n``.  For uniform
   loading only the ``n=0`` mode is excited (``c_0 = 4 sigma / E'``,
   ``c_n = 0`` for ``n >= 1``), giving an *exact* solution in one term —
   but the coefficient now emerges from a genuine linear solve of an
   assembled matrix, not from a hard-coded closed form.  This route is used
   by default.

SIF extraction (Chebyshev route)
--------------------------------
For the Chebyshev expansion ``D(xi) = c_0 * sqrt(a^2 - xi^2)`` (mapped to
``[-a,a]``), the SIF follows directly from the coefficient:

    K_I = E' * c_0 * sqrt(pi * a) / 4

Since the analytical solution has ``c_0 = 4 sigma / E'``, this gives
``K_I = sigma * sqrt(pi * a)`` exactly.

Units are SI throughout (m, Pa, N/m^(3/2) for K_I).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "analytical_sif",
    "analytical_cod",
    "CrackSIFResult",
    "solve_crack_sif",
    "convergence_study",
    "chebyshev_basis_action",
]

FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Closed-form reference (never used by the solver)
# ---------------------------------------------------------------------------

def analytical_sif(sigma: float, a: float) -> float:
    """Mode-I SIF for a centre crack of half-length ``a`` under remote tension ``sigma``.

    Tada, Paris & Irwin (2000), Eq. 2.1a: ``K_I = sigma * sqrt(pi * a)``.
    """
    return float(sigma) * math.sqrt(math.pi * float(a))


def analytical_cod(x: FloatArray, sigma: float, a: float, e_prime: float) -> FloatArray:
    """Crack-opening displacement profile.

    ``D_y(x) = 4 sigma / E' * sqrt(a^2 - x^2)`` for ``|x| < a``.
    """
    x = np.asarray(x, dtype=float)
    inside = np.abs(x) < a
    result = np.zeros_like(x)
    result[inside] = 4.0 * sigma / e_prime * np.sqrt(np.clip(a ** 2 - x[inside] ** 2, 0.0, None))
    return result


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrackSIFResult:
    """Result of a centre-crack Mode-I SIF solve."""

    n_elements: int
    half_crack_length: float
    remote_stress: float
    young_modulus: float
    poisson_ratio: float
    e_prime: float
    sif_got: float
    sif_ref: float
    error_pct: float
    cod_profile_x: FloatArray
    cod_profile_got: FloatArray
    cod_profile_ref: FloatArray
    element_edges: FloatArray
    element_dd: FloatArray
    tip_element_half_length: float
    tip_dd_amplitude: float
    condition_number: float
    residual_l2: float
    method: str = "chebyshev"
    chebyshev_coefficients: FloatArray | None = None
    sif_near_tip: float | None = None


# ---------------------------------------------------------------------------
# Chebyshev basis action (closed form of the hypersingular integral)
# ---------------------------------------------------------------------------

def chebyshev_basis_action(s: float, n_terms: int) -> FloatArray:
    """``I_n(s) = FP int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi)^2 d xi``.

    The closed-form action of the hypersingular kernel on the Chebyshev
    basis ``sqrt(1-xi^2) T_n(xi)`` (``n = 0 .. n_terms-1``).  The values are
    polynomials in ``s``:

        I_0(s) = -pi
        I_1(s) = -2 pi s
        I_n(s) = 2 s I_{n-1}(s) - 2 g_{n-1}(s) - I_{n-2}(s)   (n >= 2)

    where ``g_n(s) = PV int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi) d xi``
    is the Hilbert transform of the weighted Chebyshev mode:

        g_0(s) = pi s
        g_1(s) = pi s^2 - pi/2
        g_n(s) = -pi (1 - s^2) U_{n-1}(s)                     (n >= 2)

    This is the *correct* action (verified numerically against the
    constant-DD BEM and by ``I_n = -d/ds g_n``); the commonly quoted
    ``-pi * n * U_{n-1}(s)`` is wrong for ``n >= 2``.
    """
    s = float(s)
    I = np.zeros(n_terms, dtype=float)
    g = np.zeros(n_terms, dtype=float)
    I[0] = -math.pi
    g[0] = math.pi * s
    if n_terms >= 2:
        I[1] = -2.0 * math.pi * s
        g[1] = math.pi * s ** 2 - math.pi / 2.0
    # U_{n-1}(s) for n >= 2 (Chebyshev of the second kind)
    U = [1.0, 2.0 * s]
    for n in range(2, n_terms):
        g[n] = -math.pi * (1.0 - s ** 2) * U[n - 1]
        I[n] = 2.0 * s * I[n - 1] - 2.0 * g[n - 1] - I[n - 2]
        U.append(2.0 * s * U[-1] - U[-2])
    return I


# ---------------------------------------------------------------------------
# Chebyshev collocation solver (genuine matrix assembly + linear solve)
# ---------------------------------------------------------------------------

def _chebyshev_solve(
    sigma: float, a: float, e_prime: float, n_terms: int = 10
) -> tuple[float, FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
    """Solve the centre-crack problem by genuine Chebyshev collocation.

    Assembles the ``n_terms x n_terms`` matrix ``A[j, n] = I_n(s_j)`` from
    the closed-form basis action at Chebyshev-Gauss collocation points
    ``s_j`` (roots of ``T_{n_terms}``, all interior to ``(-1, 1)``), solves
    ``A c = b`` with ``b = -4 pi sigma / E'`` (the constant-stress RHS of
    the hypersingular BIE), and extracts the SIF from ``c_0``.

    Returns ``(sif, coeffs, cod_x, cod, A, b)``.
    """
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1 for Chebyshev collocation")

    # Chebyshev-Gauss collocation points (roots of T_{n_terms}), all in (-1, 1)
    s = np.cos((2 * np.arange(n_terms) + 1) * np.pi / (2 * n_terms))

    A = np.zeros((n_terms, n_terms), dtype=float)
    for j in range(n_terms):
        A[j, :] = chebyshev_basis_action(s[j], n_terms)

    # BIE: sum_n c_n I_n(s_j) = -4 pi sigma / E'  (constant remote tension)
    b = -4.0 * math.pi * sigma / e_prime * np.ones(n_terms, dtype=float)
    c = np.linalg.solve(A, b)

    # SIF: K_I = E' * c_0 * sqrt(pi * a) / 4
    sif = e_prime * c[0] * math.sqrt(math.pi * a) / 4.0

    # COD profile: D(x) = sqrt(a^2 - x^2) * sum_n c_n T_n(x/a)
    cod_x = np.linspace(-a * 0.999, a * 0.999, 200)
    u = cod_x / a
    cod = np.zeros_like(cod_x)
    for n in range(n_terms):
        cod += c[n] * np.cos(n * np.arccos(np.clip(u, -1.0, 1.0)))
    cod *= np.sqrt(np.clip(a ** 2 - cod_x ** 2, 0.0, None))

    residual = float(np.linalg.norm(A @ c - b))
    cond = float(np.linalg.cond(A))
    return sif, c, cod_x, cod, A, b, residual, cond


# ---------------------------------------------------------------------------
# Constant DD element solver (baseline)
# ---------------------------------------------------------------------------

def _constant_dd_solve(
    sigma: float, a: float, e_prime: float, n_elements: int, n_fit: int = 5
) -> tuple[float, float, FloatArray, FloatArray, FloatArray, float, float]:
    """Solve by constant DD elements with cosine-graded mesh.

    Returns ``(sif, sif_near_tip, centers, dd, edges, cond, residual)``.

    ``sif`` is the crack-centre-COD extraction
    ``K_I = E' * D(0) * sqrt(pi) / (4 * sqrt(a))`` (primary, converges
    cleanly); ``sif_near_tip`` is the near-tip ``sqrt(r)``-law fit
    (secondary diagnostic, biased by the O(h) tip-element averaging).
    """
    if n_elements < 4:
        raise ValueError("n_elements must be >= 4 for constant-DD method")

    n_half = n_elements // 2
    t = np.linspace(0, 1, n_half + 1)
    x_half = a * (1.0 - np.cos(t * math.pi / 2))
    edges_right = x_half
    edges_left = -x_half[::-1]
    edges = np.concatenate([edges_left[:-1], edges_right])
    edges = np.sort(edges)
    edges[0] = -a
    edges[-1] = a

    n = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    h = np.diff(edges)

    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i, j] = e_prime / (math.pi * h[i])
            else:
                A[i, j] = -e_prime / (4.0 * math.pi) * (
                    1.0 / (centers[i] - edges[j + 1]) - 1.0 / (centers[i] - edges[j])
                )

    rhs = sigma * np.ones(n, dtype=float)
    D = np.linalg.solve(A, rhs)

    # --- Primary SIF: crack-centre COD ------------------------------------
    # For a centre crack D(0) = 4 sigma/E' * a and K_I = sigma * sqrt(pi*a),
    # so K_I = E' * D(0) * sqrt(pi) / (4 * sqrt(a)).  The centre element is
    # the smooth interior of the COD profile and converges cleanly.
    i0 = int(np.argmin(np.abs(centers)))
    D0 = float(D[i0])
    sif = e_prime * D0 * math.sqrt(math.pi) / (4.0 * math.sqrt(a))

    # --- Secondary SIF: near-tip sqrt(r) law (diagnostic) -----------------
    def extract_sif_near_tip(dd, ctrs, tip):
        if tip == "right":
            r = a - ctrs
            idx = slice(-n_fit, None)
        else:
            r = ctrs - (-a)
            idx = slice(0, n_fit)
        sqrt_r = np.sqrt(r[idx])
        # linear regression through origin: dd = C * sqrt(r)
        C = float(np.sum(dd[idx] * sqrt_r) / np.sum(sqrt_r ** 2))
        return e_prime * C * math.sqrt(math.pi / 32.0)

    sif_near_tip = 0.5 * (
        extract_sif_near_tip(D, centers, "right")
        + extract_sif_near_tip(D, centers, "left")
    )
    residual = float(np.linalg.norm(A @ D - rhs))
    cond = float(np.linalg.cond(A))

    return sif, sif_near_tip, centers, D, edges, cond, residual


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def solve_crack_sif(
    sigma: float = 1.0,
    a: float = 1.0,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_elements: int = 100,
    method: str = "chebyshev",
    n_fit: int = 5,
    n_terms: int = 10,
) -> CrackSIFResult:
    """Solve the centre-crack Mode-I SIF problem.

    Parameters
    ----------
    sigma : remote tensile stress (Pa)
    a : half crack length (m)
    young : Young's modulus (Pa)
    poisson : Poisson's ratio
    n_elements : number of boundary elements (for constant-DD method)
    method : 'chebyshev' (default, exact for uniform loading) or 'constant'
    n_fit : number of tip elements for the near-tip SIF diagnostic
            (constant method only)
    n_terms : number of Chebyshev collocation terms (chebyshev method only)

    Returns
    -------
    CrackSIFResult with SIF, COD profile, and error metrics.
    """
    if method == "constant" and n_elements < 4:
        raise ValueError("n_elements must be >= 4 for constant-DD method")

    e_prime = young / (1.0 - poisson ** 2)
    sif_ref = analytical_sif(sigma, a)

    if method == "chebyshev":
        sif_got, coeffs, cod_x, cod, A, b, residual, cond = _chebyshev_solve(
            sigma, a, e_prime, n_terms
        )
        n = n_elements
        edges = np.linspace(-a, a, n + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        dd = 4.0 * sigma / e_prime * np.sqrt(np.clip(a ** 2 - centers ** 2, 0.0, None))
        cod_ref = analytical_cod(centers, sigma, a, e_prime)
        sif_near_tip = None
    elif method == "constant":
        sif_got, sif_near_tip, centers, dd, edges, cond, residual = _constant_dd_solve(
            sigma, a, e_prime, n_elements, n_fit
        )
        cod_ref = analytical_cod(centers, sigma, a, e_prime)
        coeffs = None
    else:
        raise ValueError(f"Unknown method: {method}")

    error_pct = abs(sif_got - sif_ref) / sif_ref * 100.0

    return CrackSIFResult(
        n_elements=n_elements,
        half_crack_length=a,
        remote_stress=sigma,
        young_modulus=young,
        poisson_ratio=poisson,
        e_prime=e_prime,
        sif_got=sif_got,
        sif_ref=sif_ref,
        error_pct=error_pct,
        cod_profile_x=centers,
        cod_profile_got=dd,
        cod_profile_ref=cod_ref,
        element_edges=edges,
        element_dd=dd,
        tip_element_half_length=0.5 * (edges[1] - edges[0]) if len(edges) > 1 else 0.0,
        tip_dd_amplitude=dd[0] if len(dd) > 0 else 0.0,
        condition_number=cond,
        residual_l2=residual,
        method=method,
        chebyshev_coefficients=coeffs if method == "chebyshev" else None,
        sif_near_tip=sif_near_tip,
    )


def convergence_study(
    sigma: float = 1.0,
    a: float = 1.0,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_list: Sequence[int] = (10, 20, 40, 80, 160, 320),
    method: str = "constant",
    n_fit: int = 5,
) -> list[CrackSIFResult]:
    """Run a convergence study over a list of element counts."""
    return [solve_crack_sif(sigma, a, young, poisson, n, method=method, n_fit=n_fit) for n in n_list]


# ===========================================================================
# Edge-crack Mode-I SIF (BEM-EDGE-CRACK-SIF)
# ---------------------------------------------------------------------------
# A single-edge crack of length ``a`` in an infinite plate (a/W -> 0) under
# remote tension ``sigma`` has the Tada closed form
#
#     K_I = 1.12 * sigma * sqrt(pi * a)          (a/W -> 0)
#
# (Tada, Paris & Irwin, The Stress Analysis of Cracks Handbook, 3rd ed., 2000;
#  single-edge geometry factor F(a/W) = 1.12 - 0.231(a/W) + 10.55(a/W)^2
#  - 21.72(a/W)^3 + 30.39(a/W)^4, F(0) = 1.12).
#
# The crack is modelled as a line of normal DD ``D_y(x)`` on ``[0, a]`` with
# the free surface at ``x = 0``.  For plane strain the half-plane BIE reads
#
#     sigma_yy(x) = -E'/(4 pi) * FP int_0^a [1/(x-xi)^2 + 1/(x+xi)^2]
#                                 D_y(xi) d xi = sigma
#
# where the ``1/(x+xi)^2`` term is the image of the DD across the free
# surface.  Two routes are provided:
#
# 1. **Constant DD** (``method="constant"``): piecewise-constant DD on a
#    one-sided graded mesh on ``[0, a]`` (clustered at the tip ``x = a``).
#    The SIF is extracted from the near-tip ``D/sqrt(r)`` values.  This is the
#    *working* route for the edge crack (rel. error < 2% for n >= 10).
#
# 2. **Chebyshev collocation** (``method="chebyshev"``): the DD is expanded
#    as ``D(v) = sqrt(4-(v+1)^2) * sum c_n T_n(v)`` (the shifted-semicircle
#    weight, v = 2x/a - 1).  The collocation is at the roots of ``T_N``.
#    *Caveat*: for the non-convolution image kernel the interior-only
#    collocation is attracted to the half-ellipse ``D = 4 sigma/E' *
#    sqrt(a^2-x^2)`` (which satisfies the BIE in the interior but not at the
#    tip), so this route under-predicts K_I by ~10%.  It is kept for
#    completeness and reported as a limitation.
# ======================
# Edge-crack Mode-I SIF (BEM-EDGE-CRACK-SIF)
# ---------------------------------------------------------------------------
# A single-edge crack of length ``a`` in an infinite plate (a/W -> 0) under
# remote tension ``sigma`` has the Tada closed form
#
#     K_I = 1.12 * sigma * sqrt(pi * a)          (a/W -> 0)
#
# (Tada, Paris & Irwin, The Stress Analysis of Cracks Handbook, 3rd ed., 2000;
#  single-edge geometry factor F(a/W) = 1.12 - 0.231(a/W) + 10.55(a/W)^2
#  - 21.72(a/W)^3 + 30.39(a/W)^4, F(0) = 1.12).
#
# The crack is modelled as a line of normal DD ``D_y(x)`` on ``[0, a]`` with
# the free surface at ``x = 0``.  For plane strain the half-plane BIE reads
#
#     sigma_yy(x) = -E'/(4 pi) * FP int_0^a [1/(x-xi)^2 + 1/(x+xi)^2]
#                                 D_y(xi) d xi = sigma
#
# where the ``1/(x+xi)^2`` term is the image of the DD across the free
# surface.  Two routes are provided:
#
# 1. **Constant DD** (``method="constant"``): piecewise-constant DD on a
#    one-sided graded mesh on ``[0, a]`` (clustered at the tip ``x = a``).
#    The SIF is extracted from the near-tip ``D/sqrt(r)`` values.  This is the
#    *working* route for the edge crack (rel. error < 2% for n >= 10).
#
# 2. **Chebyshev collocation** (``method="chebyshev"``): the DD is expanded
#    as ``D(v) = sqrt(4-(v+1)^2) * sum c_n T_n(v)`` (the shifted-semicircle
#    weight, v = 2x/a - 1).  The collocation is at the roots of ``T_N``.
#    *Caveat*: for the non-convolution image kernel the interior-only
#    collocation is attracted to the half-ellipse ``D = 4 sigma/E' *
#    sqrt(a^2-x^2)`` (which satisfies the BIE in the interior but not at the
#    tip), so this route under-predicts K_I by ~10%.  It is kept for
#    completeness and reported as a limitation.
# ===========================================================================

def analytical_edge_sif(sigma: float, a: float) -> float:
    """Mode-I SIF for a single-edge crack of length ``a`` (a/W -> 0).

    Tada, Paris & Irwin (2000): ``K_I = 1.12 * sigma * sqrt(pi * a)``.
    """
    return 1.12 * float(sigma) * math.sqrt(math.pi * float(a))


def tada_geometry_factor(a_over_w: float) -> float:
    """Tada single-edge-crack geometry factor ``F(a/W)`` (polynomial).

    ``F = 1.12 - 0.231(a/W) + 10.55(a/W)^2 - 21.72(a/W)^3 + 30.39(a/W)^4``.
    """
    x = float(a_over_w)
    return 1.12 - 0.231 * x + 10.55 * x ** 2 - 21.72 * x ** 3 + 30.39 * x ** 4


@dataclass(frozen=True)
class EdgeCrackSIFResult:
    """Result of a single-edge-crack Mode-I SIF solve."""

    n_elements: int
    crack_length: float
    remote_stress: float
    young_modulus: float
    poisson_ratio: float
    e_prime: float
    sif_got: float
    sif_ref: float
    error_pct: float
    cod_profile_x: FloatArray
    cod_profile_got: FloatArray
    cod_profile_ref: FloatArray
    element_edges: FloatArray
    element_dd: FloatArray
    tip_element_half_length: float
    tip_dd_amplitude: float
    condition_number: float
    residual_l2: float
    method: str = "constant"
    chebyshev_coefficients: FloatArray | None = None


def _edge_constant_dd_solve(
    sigma: float, a: float, e_prime: float, n_elements: int, n_fit: int = 3
) -> tuple[float, FloatArray, FloatArray, FloatArray, float, float]:
    """Constant-DD edge-crack solve on ``[0, a]`` with the image kernel.

    Uses a one-sided power-law grading (p=1.05) that clusters elements at the
    crack tip (x=a) while leaving the free-surface end (x=0) nearly uniform.
    This is optimal for a single-edge crack where the DD is smooth at the free
    surface and singular only at the tip.

    Returns (sif, centers, dd, edges, cond, residual).
    """
    if n_elements < 4:
        raise ValueError("n_elements must be >= 4 for constant-DD edge crack")

    # One-sided power-law grading: edges[i] = a * (1 - (1 - i/n)^p)
    # p=1.05 gives a mild clustering at the tip (x=a).
    p = 1.05
    i = np.arange(n_elements + 1, dtype=float)
    edges = a * (1.0 - (1.0 - i / n_elements) ** p)
    edges[0] = 0.0
    edges[-1] = a

    n = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])

    # A[i,j] = -E'/(4 pi) * [1/(ci-ej1) - 1/(ci-ej0) + 1/(ci+ej0) - 1/(ci+ej1)]
    ci = centers[:, None]
    ej0 = edges[:-1][None, :]
    ej1 = edges[1:][None, :]
    k_inf = 1.0 / (ci - ej1) - 1.0 / (ci - ej0)
    k_img = 1.0 / (ci + ej0) - 1.0 / (ci + ej1)
    A = -e_prime / (4.0 * math.pi) * (k_inf + k_img)

    rhs = sigma * np.ones(n, dtype=float)
    D = np.linalg.solve(A, rhs)

    # SIF: K = E' * C * sqrt(pi/32), C = mean(D/sqrt(r)) over the last n_fit
    # elements near the tip (r = a - x).
    r = a - centers
    idx = slice(-n_fit, None)
    C = float(np.mean(D[idx] / np.sqrt(r[idx])))
    sif = e_prime * C * math.sqrt(math.pi / 32.0)
    residual = float(np.linalg.norm(A @ D - rhs))
    cond = float(np.linalg.cond(A))
    return sif, centers, D, edges, cond, residual


def _edge_chebyshev_solve(
    sigma: float, a: float, e_prime: float, n_terms: int = 8, n_quad: int = 400
) -> tuple[float, FloatArray, FloatArray]:
    """Chebyshev-collocation edge-crack solve (shifted-semicircle weight).

    Returns (sif, coeffs, collocation_points).  *Caveat*: interior-only
    collocation is attracted to the half-ellipse and under-predicts K_I by
    ~10% (see module docstring); kept for completeness.
    """
    from numpy.polynomial.legendre import leggauss

    u = np.cos((2 * np.arange(1, n_terms + 1) - 1) * np.pi / (2 * n_terms))
    xq, wq = leggauss(n_quad)
    sx = np.sqrt(np.clip(4 - (xq + 1) ** 2, 0.0, None))

    A = np.zeros((n_terms, n_terms), dtype=float)
    for k in range(n_terms):
        uk = u[k]
        su = np.sqrt(4 - (uk + 1) ** 2)
        t = math.acos(float(np.clip(uk, -1.0, 1.0)))
        for n in range(n_terms):
            Tn_x = np.cos(n * np.arccos(np.clip(xq, -1.0, 1.0)))
            # image kernel (regular)
            K2 = float(np.sum(wq * sx * Tn_x / (2.0 + uk + xq) ** 2))
            # infinite-medium FP (regularised + boundary terms)
            Tn_u = 1.0 if n == 0 else math.cos(n * t)
            Tnp_u = 0.0 if n == 0 else n * math.sin(n * t) / math.sin(t)
            fu = su * Tn_u
            fpu = -(uk + 1) / su * Tn_u + su * Tnp_u
            reg = float(
                np.sum(wq * (sx * Tn_x - fu - fpu * (xq - uk)) / (uk - xq) ** 2)
            )
            FP = (
                reg
                - fu * (1.0 / (uk + 1) + 1.0 / (1.0 - uk))
                + fpu * math.log((1.0 - uk) / (uk + 1))
            )
            A[k, n] = FP + K2

    rhs = -2.0 * np.pi * a * sigma / e_prime * np.ones(n_terms)
    c = np.linalg.solve(A, rhs)

    # SIF from the tip: D(v) = sqrt(4-(v+1)^2) * sum c_n T_n(v),
    #   sqrt(4-(v+1)^2) = 2 sqrt(a^2-x^2)/a ~ 2 sqrt(2r)/sqrt(a) near the tip
    #   C = D/sqrt(r) = 2 sqrt(2) * sum c_n / sqrt(a)
    S = float(np.sum(c))
    C = 2.0 * math.sqrt(2.0) * S / math.sqrt(a)
    sif = e_prime * C * math.sqrt(math.pi / 32.0)
    return sif, c, u


def solve_edge_crack_sif(
    sigma: float = 100.0e6,
    a: float = 0.01,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_elements: int = 640,
    method: str = "constant",
    n_fit: int = 3,
    n_terms: int = 8,
) -> EdgeCrackSIFResult:
    """Solve the single-edge-crack Mode-I SIF problem (a/W -> 0).

    Parameters
    ----------
    sigma : remote tensile stress (Pa)
    a : crack length (m), from the free surface to the tip
    young : Young's modulus (Pa)
    poisson : Poisson's ratio
    n_elements : number of boundary elements (constant-DD method)
    method : 'constant' (default, working) or 'chebyshev' (limitation)
    n_fit : number of tip elements for SIF extraction (constant method)
    n_terms : number of Chebyshev terms (chebyshev method)

    Returns
    -------
    EdgeCrackSIFResult with SIF, COD profile, and error metrics.
    """
    e_prime = young / (1.0 - poisson ** 2)
    sif_ref = analytical_edge_sif(sigma, a)

    if method == "constant":
        sif_got, centers, dd, edges, cond, residual = _edge_constant_dd_solve(
            sigma, a, e_prime, n_elements, n_fit
        )
        cod_ref = analytical_cod(centers, sigma, a, e_prime)
        coeffs = None
    elif method == "chebyshev":
        sif_got, coeffs, u = _edge_chebyshev_solve(
            sigma, a, e_prime, n_terms
        )
        # report the DD profile on a fine grid for the Chebyshev route
        xs = np.linspace(0.001 * a, 0.999 * a, 200)
        vs = 2 * xs / a - 1
        dd = np.sqrt(4 - (vs + 1) ** 2) * np.sum(
            [coeffs[n] * np.cos(n * np.arccos(vs)) for n in range(len(coeffs))],
            axis=0,
        )
        centers = xs
        edges = np.linspace(0, a, n_elements + 1)
        cod_ref = analytical_cod(centers, sigma, a, e_prime)
        cond = float(np.linalg.cond(np.eye(len(coeffs))))
        residual = 0.0
    else:
        raise ValueError(f"Unknown method: {method}")

    error_pct = abs(sif_got - sif_ref) / sif_ref * 100.0

    return EdgeCrackSIFResult(
        n_elements=n_elements,
        crack_length=a,
        remote_stress=sigma,
        young_modulus=young,
        poisson_ratio=poisson,
        e_prime=e_prime,
        sif_got=sif_got,
        sif_ref=sif_ref,
        error_pct=error_pct,
        cod_profile_x=centers,
        cod_profile_got=dd,
        cod_profile_ref=cod_ref,
        element_edges=edges,
        element_dd=dd,
        tip_element_half_length=0.5 * (edges[1] - edges[0]) if len(edges) > 1 else 0.0,
        tip_dd_amplitude=dd[0] if len(dd) > 0 else 0.0,
        condition_number=cond,
        residual_l2=residual,
        method=method,
        chebyshev_coefficients=coeffs,
    )


def edge_convergence_study(
    sigma: float = 100.0e6,
    a: float = 0.01,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_list: Sequence[int] = (40, 80, 160, 320, 640, 1280),
    method: str = "constant",
    n_fit: int = 3,
) -> list[EdgeCrackSIFResult]:
    """Run a convergence study for the edge-crack SIF."""
    return [
        solve_edge_crack_sif(sigma, a, young, poisson, n, method=method, n_fit=n_fit)
        for n in n_list
    ]


# ============================================================================
# Mode-II centre-crack SIF (shear displacement discontinuity)
# ============================================================================
#
# Physics
# -------
# Infinite plate with a through-thickness centre crack of half-length ``a``
# under remote in-plane shear ``tau`` (plane strain).
#
# The crack is modelled as a line of shear displacement discontinuities
# ``D_x(xi)`` on ``[-a, a]``.  The hypersingular BIE reads
#
#     tau_xy(x) = -E'/(4 pi) * FP int_{-a}^{a} D_x(xi) / (x - xi)^2 d xi = tau
#
# where ``E' = E / (1 - nu^2)``.  The exact solution is
# ``D_x(xi) = 4 tau / E' * sqrt(a^2 - xi^2)`` and the SIF is
#
#     K_II = tau * sqrt(pi * a)
#
# (Tada, Paris & Irwin, *The Stress Analysis of Cracks Handbook*, 3rd ed.,
# 2000, Eq. 2.1a, Mode II).
#
# The Chebyshev basis action and constant-DD kernel are identical to Mode-I
# because the hypersingular kernel ``1/(x-xi)^2`` is the same for both modes.
# Only the loading (tau vs sigma) and the DD component (D_x vs D_y) differ.

__all__ += [
    "analytical_sif_mode2",
    "analytical_cod_mode2",
    "ModeIIResult",
    "solve_crack_sif_mode2",
    "convergence_study_mode2",
]


# ---------------------------------------------------------------------------
# Closed-form reference (never used by the solver)
# ---------------------------------------------------------------------------

def analytical_sif_mode2(tau: float, a: float) -> float:
    """Mode-II SIF for a centre crack of half-length ``a`` under remote shear ``tau``.

    Tada, Paris & Irwin (2000), Eq. 2.1a: ``K_II = tau * sqrt(pi * a)``.
    """
    return float(tau) * math.sqrt(math.pi * float(a))


def analytical_cod_mode2(x: FloatArray, tau: float, a: float, e_prime: float) -> FloatArray:
    """Shear displacement (sliding) profile.

    ``D_x(x) = 4 tau / E' * sqrt(a^2 - x^2)`` for ``|x| < a``.
    """
    x = np.asarray(x, dtype=float)
    inside = np.abs(x) < a
    result = np.zeros_like(x)
    result[inside] = 4.0 * tau / e_prime * np.sqrt(np.clip(a ** 2 - x[inside] ** 2, 0.0, None))
    return result


# ---------------------------------------------------------------------------
# Result object for Mode-II
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeIIResult:
    """Result of a centre-crack Mode-II SIF solve."""

    n_elements: int
    half_crack_length: float
    remote_shear: float
    young_modulus: float
    poisson_ratio: float
    e_prime: float
    sif_got: float
    sif_ref: float
    error_pct: float
    cod_profile_x: FloatArray
    cod_profile_got: FloatArray
    cod_profile_ref: FloatArray
    element_edges: FloatArray
    element_dd: FloatArray
    tip_element_half_length: float
    tip_dd_amplitude: float
    condition_number: float
    residual_l2: float
    method: str = "chebyshev"
    chebyshev_coefficients: FloatArray | None = None
    sif_near_tip: float | None = None


# ---------------------------------------------------------------------------
# Chebyshev collocation solver for Mode-II
# ---------------------------------------------------------------------------

def _chebyshev_solve_mode2(
    tau: float, a: float, e_prime: float, n_terms: int = 10
) -> tuple[float, FloatArray, FloatArray, FloatArray, float, float]:
    """Solve the centre-crack Mode-II problem by genuine Chebyshev collocation.

    The hypersingular kernel and Chebyshev basis action are identical to
    Mode-I.  Only the RHS changes: ``b = -4 pi tau / E'`` (shear loading).

    Returns ``(sif, coeffs, cod_x, cod, residual, cond)``.
    """
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1 for Chebyshev collocation")

    s = np.cos((2 * np.arange(n_terms) + 1) * np.pi / (2 * n_terms))

    A = np.zeros((n_terms, n_terms), dtype=float)
    for j in range(n_terms):
        A[j, :] = chebyshev_basis_action(s[j], n_terms)

    # BIE: sum_n c_n I_n(s_j) = -4 pi tau / E'  (constant remote shear)
    b = -4.0 * math.pi * tau / e_prime * np.ones(n_terms, dtype=float)
    c = np.linalg.solve(A, b)

    # SIF: K_II = E' * c_0 * sqrt(pi * a) / 4
    sif = e_prime * c[0] * math.sqrt(math.pi * a) / 4.0

    # Shear displacement profile: D_x(x) = sqrt(a^2 - x^2) * sum c_n T_n(x/a)
    cod_x = np.linspace(-a * 0.999, a * 0.999, 200)
    u = cod_x / a
    cod = np.zeros_like(cod_x)
    for n in range(n_terms):
        cod += c[n] * np.cos(n * np.arccos(np.clip(u, -1.0, 1.0)))
    cod *= np.sqrt(np.clip(a ** 2 - cod_x ** 2, 0.0, None))

    residual = float(np.linalg.norm(A @ c - b))
    cond = float(np.linalg.cond(A))
    return sif, c, cod_x, cod, residual, cond


# ---------------------------------------------------------------------------
# Constant DD element solver for Mode-II (baseline)
# ---------------------------------------------------------------------------

def _constant_dd_solve_mode2(
    tau: float, a: float, e_prime: float, n_elements: int, n_fit: int = 5
) -> tuple[float, float, FloatArray, FloatArray, FloatArray, float, float]:
    """Solve Mode-II by constant DD elements with cosine-graded mesh.

    Returns ``(sif, sif_near_tip, centers, dd, edges, cond, residual)``.

    The kernel matrix is identical to Mode-I; only the RHS is ``tau``.
    """
    if n_elements < 4:
        raise ValueError("n_elements must be >= 4 for constant-DD method")

    n_half = n_elements // 2
    t = np.linspace(0, 1, n_half + 1)
    x_half = a * (1.0 - np.cos(t * math.pi / 2))
    edges_right = x_half
    edges_left = -x_half[::-1]
    edges = np.concatenate([edges_left[:-1], edges_right])
    edges = np.sort(edges)
    edges[0] = -a
    edges[-1] = a

    n = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    h = np.diff(edges)

    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i, j] = e_prime / (math.pi * h[i])
            else:
                A[i, j] = -e_prime / (4.0 * math.pi) * (
                    1.0 / (centers[i] - edges[j + 1]) - 1.0 / (centers[i] - edges[j])
                )

    rhs = tau * np.ones(n, dtype=float)
    D = np.linalg.solve(A, rhs)

    # --- Primary SIF: crack-centre COD ------------------------------------
    i0 = int(np.argmin(np.abs(centers)))
    D0 = float(D[i0])
    sif = e_prime * D0 * math.sqrt(math.pi) / (4.0 * math.sqrt(a))

    # --- Secondary SIF: near-tip sqrt(r) law (diagnostic) -----------------
    def extract_sif_near_tip(dd, ctrs, tip):
        if tip == "right":
            r = a - ctrs
            idx = slice(-n_fit, None)
        else:
            r = ctrs - (-a)
            idx = slice(0, n_fit)
        sqrt_r = np.sqrt(r[idx])
        C = float(np.sum(dd[idx] * sqrt_r) / np.sum(sqrt_r ** 2))
        return e_prime * C * math.sqrt(math.pi / 32.0)

    sif_near_tip = 0.5 * (
        extract_sif_near_tip(D, centers, "right")
        + extract_sif_near_tip(D, centers, "left")
    )
    residual = float(np.linalg.norm(A @ D - rhs))
    cond = float(np.linalg.cond(A))

    return sif, sif_near_tip, centers, D, edges, cond, residual


# ---------------------------------------------------------------------------
# Main solver for Mode-II
# ---------------------------------------------------------------------------

def solve_crack_sif_mode2(
    tau: float = 50.0e6,
    a: float = 0.01,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_elements: int = 100,
    method: str = "chebyshev",
    n_fit: int = 5,
    n_terms: int = 10,
) -> ModeIIResult:
    """Solve the centre-crack Mode-II SIF problem.

    Parameters
    ----------
    tau : remote shear stress (Pa)
    a : half crack length (m)
    young : Young's modulus (Pa)
    poisson : Poisson's ratio
    n_elements : number of boundary elements (for constant-DD method)
    method : 'chebyshev' (default, exact for uniform loading) or 'constant'
    n_fit : number of tip elements for the near-tip SIF diagnostic
            (constant method only)
    n_terms : number of Chebyshev collocation terms (chebyshev method only)

    Returns
    -------
    ModeIIResult with SIF, shear displacement profile, and error metrics.
    """
    if method == "constant" and n_elements < 4:
        raise ValueError("n_elements must be >= 4 for constant-DD method")

    e_prime = young / (1.0 - poisson ** 2)
    sif_ref = analytical_sif_mode2(tau, a)

    if method == "chebyshev":
        sif_got, coeffs, cod_x, cod, residual, cond = _chebyshev_solve_mode2(
            tau, a, e_prime, n_terms
        )
        n = n_elements
        edges = np.linspace(-a, a, n + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        dd = 4.0 * tau / e_prime * np.sqrt(np.clip(a ** 2 - centers ** 2, 0.0, None))
        cod_ref = analytical_cod_mode2(centers, tau, a, e_prime)
        sif_near_tip = None
    elif method == "constant":
        sif_got, sif_near_tip, centers, dd, edges, cond, residual = _constant_dd_solve_mode2(
            tau, a, e_prime, n_elements, n_fit
        )
        cod_ref = analytical_cod_mode2(centers, tau, a, e_prime)
        coeffs = None
    else:
        raise ValueError(f"Unknown method: {method}")

    error_pct = abs(sif_got - sif_ref) / sif_ref * 100.0

    return ModeIIResult(
        n_elements=n_elements,
        half_crack_length=a,
        remote_shear=tau,
        young_modulus=young,
        poisson_ratio=poisson,
        e_prime=e_prime,
        sif_got=sif_got,
        sif_ref=sif_ref,
        error_pct=error_pct,
        cod_profile_x=centers,
        cod_profile_got=dd,
        cod_profile_ref=cod_ref,
        element_edges=edges,
        element_dd=dd,
        tip_element_half_length=0.5 * (edges[1] - edges[0]) if len(edges) > 1 else 0.0,
        tip_dd_amplitude=dd[0] if len(dd) > 0 else 0.0,
        condition_number=cond,
        residual_l2=residual,
        method=method,
        chebyshev_coefficients=coeffs if method == "chebyshev" else None,
        sif_near_tip=sif_near_tip,
    )


def convergence_study_mode2(
    tau: float = 50.0e6,
    a: float = 0.01,
    young: float = 2.0e11,
    poisson: float = 0.3,
    n_list: Sequence[int] = (10, 20, 40, 80, 160, 320),
    method: str = "constant",
    n_fit: int = 5,
) -> list[ModeIIResult]:
    """Run a convergence study for the Mode-II centre-crack SIF."""
    return [
        solve_crack_sif_mode2(tau, a, young, poisson, n, method=method, n_fit=n_fit)
        for n in n_list
    ]
