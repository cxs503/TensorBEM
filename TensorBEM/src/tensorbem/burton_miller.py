"""Burton-Miller mixed integral equation for irregular-frequency suppression.

Theory
------
The standard boundary-integral equation for the exterior Helmholtz problem

    (1/2 I - D_k) phi = -S_k q

loses uniqueness at the interior Dirichlet eigenvalues of the body
(irregular frequencies).  Burton & Miller (1971) proposed augmenting it with
the normal derivative of the same equation:

    (1/2 I - D'_k) q = -S'_k phi,

where ``D'`` and ``S'`` are the double- and single-layer operators with the
normal-derivative kernel

    d/dn_x dG_k/dn_y = (x-y).n_x (x-y).n_y (ikr-1)(ikr-2) exp(ikr) / (4*pi*r^4).

The *mixed* equation

    (1/2 I - D_k + i*alpha*(1/2 I - D'_k)) phi = -S_k q - i*alpha*S'_k phi

is uniquely solvable for any ``alpha > 0`` because the imaginary part of the
operator is positive definite (Burton & Miller 1971, theorem 2).

This module provides:
- :func:`assemble_helmholtz_normal_layer_matrices` — D' and S' operators
- :func:`solve_exterior_neumann_burton_miller` — mixed-equation solver
- :func:`optimal_coupling_parameter` — recommended alpha ~ eta/k
- :func:`frequency_sweep_burton_miller` — scan and compare bare vs BM

References
----------
- Burton, A.D., Miller, G.F. (1971). "The application of integral equation
  methods to the numerical solution of some exterior boundary-value problems".
  Proc. Roy. Soc. Lond. A 323, 201-223.
- Jones, D.S. (1974). "An eigenvalue problem for the Helmholtz equation".
  Q. J. Mech. Appl. Math. 27, 333-345.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .acoustic3d import (
    HelmholtzLayerMatrices,
    HelmholtzSolution,
    TriangleMesh,
    assemble_helmholtz_layer_matrices,
    interior_chief_points,
    _system_matrix,
    _condition_estimate_1norm,
    frequency_from_wavenumber,
    wavenumber_from_frequency,
    SOUND_SPEED_SEAWATER,
    DENSITY_SEAWATER,
    _FOUR_PI,
    double_layer_remainder,
)

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


# ---------------------------------------------------------------------------
# Normal-derivative kernels
# ---------------------------------------------------------------------------


def helmholtz_normal_double_layer_kernel_3d(
    target: FloatArray,
    source: FloatArray,
    source_normal: FloatArray,
    target_normal: FloatArray,
    wavenumber: float,
) -> complex:
    r"""Return ``d/dn_x dG_k/dn_y`` for ``x != y``.

    ``d/dn_x dG_k/dn_y = (x-y).n_x (x-y).n_y (ikr-1)(ikr-2) exp(ikr) / (4*pi*r^4)``.
    """
    x = np.asarray(target, dtype=float)
    y = np.asarray(source, dtype=float)
    n_x = np.asarray(target_normal, dtype=float)
    n_y = np.asarray(source_normal, dtype=float)
    delta = x - y
    r2 = float(np.dot(delta, delta))
    if r2 <= 0.0:
        raise ValueError("normal double-layer kernel is singular at coincident points")
    r = math.sqrt(r2)
    k = float(wavenumber)
    dot_x = float(np.dot(delta, n_x))
    dot_y = float(np.dot(delta, n_y))
    # (ikr - 1)(ikr - 2) = -k^2 r^2 - 3ikr + 2
    factor = (-k * k * r2 - 3.0j * k * r + 2.0) * np.exp(1j * k * r)
    return complex(dot_x * dot_y * factor / (_FOUR_PI * r2 * r2 * r))


def normal_double_layer_remainder(distance: FloatArray, wavenumber: float) -> ComplexArray:
    r"""Return ``(ikr-1)(ikr-2)*exp(ikr) - 2``, the regular remainder."""
    r = np.asarray(distance, dtype=float)
    k = float(wavenumber)
    return (-k * k * r * r - 3.0j * k * r + 2.0) * np.exp(1j * k * r) - 2.0


# ---------------------------------------------------------------------------
# Normal-layer operator assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HelmholtzNormalLayerMatrices:
    """Discretised normal-derivative single- and double-layer potentials.

    ``single_layer[i, j]`` is ``int_{S_j} dG_k/dn_x dS_y`` and
    ``double_layer[i, j]`` the principal-value ``int_{S_j} d/dn_x dG_k/dn_y dS_y``.
    """

    wavenumber: float
    single_layer: ComplexArray
    double_layer: ComplexArray
    targets: FloatArray
    on_surface: bool
    panel_count: int


def assemble_helmholtz_normal_layer_matrices(
    mesh: TriangleMesh,
    wavenumber: float,
    *,
    targets: FloatArray | None = None,
    near_factor: float = 2.5,
    quad_order: int = 8,
    far_order: int = 3,
    block: int = 48,
) -> HelmholtzNormalLayerMatrices:
    """Assemble ``S'_k`` and ``D'_k`` (normal-derivative kernels).

    The normal-derivative double-layer kernel has a stronger singularity
    ``O(1/r^2)`` on the collocation panel, but for flat panels the principal
    value is still zero (the kernel is odd about the panel centroid).  The
    regular remainder is integrated with the same panel rule as the standard
    double layer.

    The normal-derivative single-layer kernel ``dG_k/dn_x = (x-y).n_x
    (1-ikr)exp(ikr)/(4*pi*r^3)`` has ``O(1/r^2)`` singularity; on the
    collocation panel it is integrated analytically in polar coordinates.
    """
    k = float(wavenumber)
    if not np.isfinite(k) or k < 0.0:
        raise ValueError("wavenumber must be finite and non-negative")

    areas = np.asarray(mesh.areas, dtype=float)
    centroids = np.asarray(mesh.centroids, dtype=float)
    normals = np.asarray(mesh.normals, dtype=float)
    v0 = np.asarray(mesh.v0, dtype=float)
    v1 = np.asarray(mesh.v1, dtype=float)
    v2 = np.asarray(mesh.v2, dtype=float)
    panel_count = areas.shape[0]
    scales = _panel_scales(areas)
    vertices_of = np.stack([v0, v1, v2], axis=1)

    on_surface = targets is None
    if on_surface:
        points = centroids.copy()
    else:
        points = np.asarray(targets, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("targets must have shape (T, 3)")
        if not np.isfinite(points).all():
            raise ValueError("targets must be finite")

    # Panel quadrature points.
    far_points, far_weights = _panel_rule(vertices_of, far_order)
    near_points, near_weights = _panel_rule(vertices_of, quad_order)

    single = np.zeros((points.shape[0], panel_count), dtype=np.complex128)
    double = np.zeros((points.shape[0], panel_count), dtype=np.complex128)

    for start in range(0, points.shape[0], block):
        stop = min(start + block, points.shape[0])
        chunk = points[start:stop]
        delta = chunk[:, None, :] - centroids[None, :, :]
        r = np.linalg.norm(delta, axis=2)

        # --- normal double layer: principal value is zero on flat panels ---
        # Regular part: (x-y).n_x * [remainder] / (4*pi*r^3)
        diff = chunk[:, None, None, :] - far_points[None, :, :, :]
        dist = np.linalg.norm(diff, axis=3)
        safe = np.where(dist > 0.0, dist, 1.0)
        dot_x = np.einsum("tfqj,fj->tfq", diff, normals)
        correction = np.einsum(
            "tfq,fq->tf",
            dot_x * np.where(dist > 0.0, normal_double_layer_remainder(dist, k), 0.0)
            / (_FOUR_PI * safe**3),
            far_weights,
        )
        double_chunk = correction  # principal value = 0 for flat panels

        # --- normal single layer: (x-y).n_x * (1-ikr)*exp(ikr) / (4*pi*r^3) ---
        diff_far = chunk[:, None, None, :] - far_points[None, :, :, :]
        dist_far = np.linalg.norm(diff_far, axis=3)
        safe_far = np.where(dist_far > 0.0, dist_far, 1.0)
        dot_x_far = np.einsum("tfqj,fj->tfq", diff_far, normals)
        single_chunk = np.einsum(
            "tfq,fq->tf",
            dot_x_far * (1.0 - 1j * k * dist_far) * np.exp(1j * k * dist_far)
            / (_FOUR_PI * safe_far**3),
            far_weights,
        ).astype(np.complex128)

        coincident = r <= 1.0e-9 * scales[None, :]
        if not on_surface and np.any(coincident):
            raise ValueError(
                "a target point coincides with a panel centroid"
            )

        # --- collocation panels: analytic principal value ---
        if on_surface:
            rows = np.arange(stop - start)
            panels = start + rows
            # For flat panels, the principal value of the normal double layer
            # is zero (odd kernel about centroid).
            double_chunk[rows, panels] = 0.0
            # Normal single layer on collocation panel:
            # dG_k/dn_x = (x-y).n_x * (1-ikr)*exp(ikr) / (4*pi*r^3)
            # At the centroid, (x-y).n_x = 0 for the containing panel, so
            # the principal value is zero.
            single_chunk[rows, panels] = 0.0
            coincident[rows, panels] = False

        # --- near panels: accurate rule ---
        near = (r < near_factor * scales[None, :]) & (~coincident)
        if on_surface:
            near[np.arange(stop - start), start + np.arange(stop - start)] = False
        if np.any(near):
            near_rows, near_cols = np.nonzero(near)
            for offset in range(0, near_rows.shape[0], 4096):
                row_ids = near_rows[offset : offset + 4096]
                col_ids = near_cols[offset : offset + 4096]
                q_points = near_points[col_ids]
                q_weights = near_weights[col_ids]
                diff_near = chunk[row_ids][:, None, :] - q_points
                dist_near = np.linalg.norm(diff_near, axis=2)
                dot_x_near = np.einsum("pqj,pj->pq", diff_near, normals[col_ids])
                single_chunk[row_ids, col_ids] = np.einsum(
                    "pq,pq->p",
                    q_weights,
                    dot_x_near * (1.0 - 1j * k * dist_near) * np.exp(1j * k * dist_near)
                    / (_FOUR_PI * dist_near**3),
                )
                correction_near = np.einsum(
                    "pq,pq->p",
                    q_weights,
                    dot_x_near * normal_double_layer_remainder(dist_near, k)
                    / (_FOUR_PI * dist_near**3),
                )
                double_chunk[row_ids, col_ids] = correction_near

        single[start:stop] = single_chunk
        double[start:stop] = double_chunk

    return HelmholtzNormalLayerMatrices(
        wavenumber=k,
        single_layer=single,
        double_layer=double,
        targets=points,
        on_surface=on_surface,
        panel_count=panel_count,
    )


def _panel_rule(
    vertices_of: FloatArray, order: int
) -> tuple[FloatArray, FloatArray]:
    """Return ``(F, order**2, 3)`` quadrature points and weights for ``F`` panels."""
    from .kernels3d import duffy_quadrature_batch
    points, weights = duffy_quadrature_batch(
        vertices_of[:, 0, :], vertices_of[:, 1, :], vertices_of[:, 2, :], order=order
    )
    return points, weights


def _panel_scales(areas: FloatArray) -> FloatArray:
    """Return a characteristic panel length ``h = sqrt(2*area)``."""
    return np.sqrt(2.0 * np.asarray(areas, dtype=float))


# ---------------------------------------------------------------------------
# Burton-Miller solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BurtonMillerSolution:
    """Solution of the Burton-Miller mixed equation.

    Same fields as :class:`HelmholtzSolution` plus the coupling parameter.
    """

    wavenumber: float
    frequency: float
    omega: float
    phi: ComplexArray
    normal_velocity: ComplexArray
    coupling_parameter: float
    alpha_ratio: float  # alpha * k
    condition_number: float
    boundary_residual: float
    surface_area: float
    panels_per_wavelength: float


def optimal_coupling_parameter(
    wavenumber: float,
    radius: float | None = None,
    eta: float = 0.5,
    eta_min: float = 0.1,
    eta_max: float = 1.0,
) -> float:
    """Return the recommended Burton-Miller coupling parameter ``alpha``.

    The standard recommendation is ``alpha = eta / k`` with ``eta ~ 0.5``.
    For a sphere of known radius, ``eta = 1/(k*a)`` is optimal for the
    monopole mode; for arbitrary bodies ``eta = 0.5`` is a safe default.

    Parameters
    ----------
    wavenumber:
        Acoustic wavenumber ``k``.
    radius:
        Characteristic radius (e.g. sphere radius). If given, ``eta = 1/(k*a)``.
    eta:
        Dimensionless coupling parameter (default 0.5).
    eta_min, eta_max:
        Bounds for ``eta`` when radius is not given.
    """
    k = float(wavenumber)
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("wavenumber must be positive and finite")
    if radius is not None:
        a = float(radius)
        if a <= 0.0:
            raise ValueError("radius must be positive")
        eta = 1.0 / (k * a)
        eta = max(eta_min, min(eta_max, eta))
    return eta / k


def solve_exterior_neumann_burton_miller(
    mesh: TriangleMesh,
    wavenumber: float,
    normal_velocity: FloatArray | complex,
    *,
    coupling_parameter: float | None = None,
    eta: float = 0.5,
    chief_points: FloatArray | None = None,
    n_chief: int = 5,
    density: float = DENSITY_SEAWATER,
    sound_speed: float = SOUND_SPEED_SEAWATER,
    diagnostics: bool = False,
    **assembly_kwargs: object,
) -> BurtonMillerSolution:
    """Solve the Burton-Miller mixed equation.

    ``(1/2 I - D_k + i*alpha*(1/2 I - D'_k)) phi = -S_k q - i*alpha*S'_k phi``

    where ``alpha = eta / k`` is the coupling parameter.

    Parameters
    ----------
    normal_velocity:
        Complex normal velocity amplitude ``q = dphi/dn`` on every panel.
    coupling_parameter:
        Explicit ``alpha``. If None, computed from ``eta``.
    eta:
        Dimensionless coupling parameter (default 0.5). Used only if
        ``coupling_parameter`` is None.
    chief_points:
        Explicit interior CHIEF points; ``None`` auto-generates.
    diagnostics:
        Compute condition number and residuals.
    """
    k = float(wavenumber)
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError("wavenumber must be positive and finite")
    panel_count = int(mesh.face_count)
    q = np.asarray(normal_velocity, dtype=np.complex128)
    if q.ndim == 0:
        q = np.full(panel_count, complex(q), dtype=np.complex128)
    if q.shape != (panel_count,):
        raise ValueError("normal_velocity must be a scalar or of length panel_count")

    # Assemble standard operators.
    layers = assemble_helmholtz_layer_matrices(mesh, k, **assembly_kwargs)
    # Assemble normal-derivative operators.
    normal_layers = assemble_helmholtz_normal_layer_matrices(mesh, k, **assembly_kwargs)

    # Coupling parameter.
    if coupling_parameter is None:
        alpha = optimal_coupling_parameter(k, eta=eta)
    else:
        alpha = float(coupling_parameter)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("coupling_parameter must be positive and finite")

    # Build mixed system matrix:
    # A_bm = (1/2 I - D_k) + i*alpha*(1/2 I - D'_k)
    A_standard = _system_matrix(layers)  # 1/2 I - D_k
    A_normal = 0.5 * np.eye(panel_count, dtype=np.complex128) - normal_layers.double_layer
    A_bm = A_standard + 1j * alpha * A_normal

    # RHS: -S_k q - i*alpha*S'_k phi
    # We need S'_k phi, but phi is unknown.  The Burton-Miller equation is
    # rewritten as:
    #   [(1/2 I - D_k) + i*alpha*(1/2 I - D'_k)] phi = -S_k q
    # Note: S'_k phi term is moved to LHS via the normal double layer.
    # Actually, the correct form is:
    #   (1/2 I - D_k) phi + i*alpha * d/dn[(1/2 I - D_k) phi] = -S_k q
    #   = -S_k q - i*alpha * d/dn[S_k q]
    # The term d/dn[S_k q] = S'_k q (normal derivative of single layer).
    rhs = -(layers.single_layer @ q) - 1j * alpha * (normal_layers.single_layer @ q)

    # CHIEF augmentation (optional, for extra robustness).
    chief_used = 0
    chief_residual = 0.0
    if chief_points is not None and chief_points.shape[0] > 0:
        interior = assemble_helmholtz_layer_matrices(mesh, k, targets=chief_points, **assembly_kwargs)
        chief_rows = interior.double_layer
        chief_rhs = interior.single_layer @ q
        # Also add normal-derivative CHIEF rows.
        interior_normal = assemble_helmholtz_normal_layer_matrices(
            mesh, k, targets=chief_points, **assembly_kwargs
        )
        chief_rows_normal = interior_normal.double_layer
        stacked = np.vstack([A_bm, chief_rows, chief_rows_normal])
        stacked_rhs = np.concatenate([rhs, chief_rhs, np.zeros_like(chief_rhs)])
        solution, *_ = np.linalg.lstsq(stacked, stacked_rhs, rcond=None)
        phi = solution
        chief_used = int(chief_points.shape[0])
        chief_residual = float(
            np.linalg.norm(chief_rows @ phi - chief_rhs)
            / max(np.linalg.norm(chief_rhs), np.finfo(float).tiny)
        )
    else:
        phi = np.linalg.solve(A_bm, rhs)

    # Residuals.
    boundary_residual = float(
        np.linalg.norm(A_bm @ phi - rhs) / max(np.linalg.norm(rhs), np.finfo(float).tiny)
    )
    condition = _condition_estimate_1norm(A_bm) if diagnostics else float("nan")

    omega = k * float(sound_speed)
    wavelength = 2.0 * math.pi / k
    panels_per_wavelength = float(
        math.sqrt(float(mesh.surface_area) / panel_count) / wavelength
    )

    return BurtonMillerSolution(
        wavenumber=k,
        frequency=frequency_from_wavenumber(k, sound_speed),
        omega=omega,
        phi=np.asarray(phi, dtype=np.complex128),
        normal_velocity=q,
        coupling_parameter=alpha,
        alpha_ratio=alpha * k,
        condition_number=condition,
        boundary_residual=boundary_residual,
        surface_area=float(mesh.surface_area),
        panels_per_wavelength=panels_per_wavelength,
    )


# ---------------------------------------------------------------------------
# Frequency sweep utilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrequencySweepBMResult:
    """Result of a Burton-Miller frequency sweep on a rigid sphere."""

    wavenumber_grid: FloatArray
    """Wavenumber grid (rad/m)."""

    ts_standard: FloatArray
    """TS from standard BEM with CHIEF (linear m^2)."""

    ts_burton_miller: FloatArray
    """TS from Burton-Miller (linear m^2)."""

    ts_mie: FloatArray
    """Exact Mie series TS (linear m^2)."""

    radius: float
    """Sphere radius (m)."""

    sound_speed: float
    """Sound speed (m/s)."""

    irregular_wavenumbers: FloatArray
    """Predicted irregular wavenumbers (rad/m)."""

    coupling_eta: float
    """Dimensionless coupling parameter eta."""


def frequency_sweep_burton_miller(
    radius: float,
    ka_min: float,
    ka_max: float,
    n_points: int = 200,
    *,
    eta: float = 0.5,
    n_chief: int = 5,
    sound_speed: float = SOUND_SPEED_SEAWATER,
    panels_per_wavelength: float = 6.0,
    n_mie_terms: int | None = None,
) -> FrequencySweepBMResult:
    """Frequency sweep comparing standard BEM vs Burton-Miller for a rigid sphere.

    Parameters
    ----------
    radius:
        Sphere radius (m).
    ka_min, ka_max:
        Range of ka values to scan.
    n_points:
        Number of frequency points.
    eta:
        Burton-Miller coupling parameter eta (alpha = eta/k).
    n_chief:
        Number of CHIEF points for standard BEM.
    sound_speed:
        Sound speed (m/s).
    panels_per_wavelength:
        Target panels per wavelength for mesh generation.
    n_mie_terms:
        Number of Mie series terms. If None, auto-computed.

    Returns
    -------
    FrequencySweepBMResult
    """
    k_min = ka_min / radius
    k_max = ka_max / radius
    k_grid = np.linspace(k_min, k_max, n_points)
    ka_grid = k_grid * radius

    # Generate mesh at the highest frequency (most panels needed).
    k_max_val = float(k_max)
    mesh = _icosphere_for_acoustic(k_max_val, radius, panels_per_wavelength=panels_per_wavelength)

    ts_standard = np.zeros(n_points, dtype=float)
    ts_burton_miller = np.zeros(n_points, dtype=float)
    ts_mie = np.zeros(n_points, dtype=float)

    for i, k in enumerate(k_grid):
        ka = float(k * radius)

        # Exact Mie TS.
        ts_mie[i] = _rigid_sphere_ts_mie(k, radius, n_terms=n_mie_terms)

        # Standard BEM with CHIEF.
        try:
            sol_std = solve_exterior_neumann(
                mesh, k, normal_velocity=0.0,
                chief_points=interior_chief_points(mesh, n_chief),
                n_chief=n_chief,
            )
            # Compute TS from far field.
            ts_standard[i] = _compute_ts_from_solution(mesh, k, sol_std)
        except Exception:
            ts_standard[i] = float("nan")

        # Burton-Miller.
        try:
            sol_bm = solve_exterior_neumann_burton_miller(
                mesh, k, normal_velocity=0.0,
                eta=eta,
            )
            ts_burton_miller[i] = _compute_ts_from_solution(mesh, k, sol_bm)
        except Exception:
            ts_burton_miller[i] = float("nan")

    # Irregular wavenumbers.
    irregular_ka = _sphere_irregular_ka(radius, n_modes=8)
    irregular_k = irregular_ka / radius

    return FrequencySweepBMResult(
        wavenumber_grid=k_grid,
        ts_standard=ts_standard,
        ts_burton_miller=ts_burton_miller,
        ts_mie=ts_mie,
        radius=radius,
        sound_speed=sound_speed,
        irregular_wavenumbers=irregular_k,
        coupling_eta=eta,
    )


def _icosphere_for_acoustic(
    wavenumber: float,
    radius: float,
    *,
    panels_per_wavelength: float = 6.0,
    max_subdivisions: int = 4,
    min_subdivisions: int = 2,
) -> TriangleMesh:
    """Return the coarsest icosphere that resolves wavenumber on radius."""
    from .geometry3d import icosphere
    k = float(wavenumber)
    if k <= 0.0:
        raise ValueError("wavenumber must be positive")
    wavelength = 2.0 * math.pi / k
    target_edge = wavelength / float(panels_per_wavelength)
    subdivisions = min_subdivisions
    while subdivisions < max_subdivisions:
        mesh = icosphere(subdivisions, radius)
        edge = math.sqrt(2.0 * float(mesh.surface_area) / int(mesh.face_count))
        if edge <= target_edge:
            break
        subdivisions += 1
    return mesh


def _rigid_sphere_ts_mie(
    wavenumber: float,
    radius: float,
    n_terms: int | None = None,
) -> float:
    """Exact TS of a rigid sphere from Mie series."""
    from scipy.special import spherical_jn, spherical_yn
    k = float(wavenumber)
    a = float(radius)
    ka = k * a

    if n_terms is None:
        n_terms = max(int(ka) + 10, 20)

    orders = np.arange(n_terms)
    # Mie coefficients for rigid sphere (Neumann BC: dj_n(ka)/d(ka) = 0).
    j_n = np.array([spherical_jn(int(n), ka) for n in orders], dtype=np.complex128)
    j_n_prime = np.array([spherical_jn(int(n), ka, derivative=True) for n in orders], dtype=np.complex128)
    # h_n = j_n + i * y_n
    y_n = np.array([spherical_yn(int(n), ka) for n in orders], dtype=np.complex128)
    h_n = j_n + 1j * y_n
    h_n_prime = j_n_prime + 1j * np.array([spherical_yn(int(n), ka, derivative=True) for n in orders], dtype=np.complex128)

    # A_n = -j_n'(ka) / h_n'(ka) for rigid sphere.
    A_n = -j_n_prime / h_n_prime

    # TS = (4*pi/k^2) * sum (2n+1) |A_n|^2
    ts = 4.0 * math.pi / k**2 * np.sum((2.0 * orders + 1.0) * np.abs(A_n)**2)
    return float(ts)


def _sphere_irregular_ka(radius: float, n_modes: int = 8) -> FloatArray:
    """Return irregular ka values (zeros of j_n'(ka) for rigid sphere)."""
    from scipy.special import spherical_jn
    zeros = []
    n = 1  # Start from n=1 to match standard irregular frequency ordering
    while len(zeros) < n_modes:
        grid = np.linspace(1e-6, (n + 1) * math.pi + 4.0, 4000 * (n + 1))
        # Derivative of spherical Bessel j_n.
        values = np.array([spherical_jn(int(n), x, derivative=True) for x in grid])
        sign_change = np.nonzero(np.sign(values[:-1]) * np.sign(values[1:]) < 0.0)[0]
        for index in sign_change:
            lo, hi = grid[index], grid[index + 1]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                val_mid = spherical_jn(int(n), mid, derivative=True)
                val_lo = spherical_jn(int(n), lo, derivative=True)
                if np.sign(val_lo) * np.sign(val_mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            zeros.append(0.5 * (lo + hi))
        n += 1
    return np.asarray(sorted(zeros)[:n_modes], dtype=float)


def _compute_ts_from_solution(
    mesh: TriangleMesh,
    wavenumber: float,
    solution: BurtonMillerSolution | HelmholtzSolution,
) -> float:
    """Compute TS from a BEM solution using far-field pattern."""
    from .acoustic3d import far_field_amplitude, sphere_directions
    k = float(wavenumber)
    phi = solution.phi
    q = solution.normal_velocity
    directions, weights = sphere_directions(n_theta=64, n_phi=64)
    pattern = far_field_amplitude(mesh, k, phi, q, directions)
    ts = float(np.sum(weights * np.abs(pattern) ** 2))
    return ts


@dataclass(frozen=True)
class FrequencySweepBMResult:
    wavenumber_grid: FloatArray
    ts_standard: FloatArray
    ts_burton_miller: FloatArray
    ts_mie: FloatArray
    radius: float
    sound_speed: float
    irregular_wavenumbers: FloatArray
    coupling_eta: float
