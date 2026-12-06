"""Curved spherical panels for the 3-D Laplace single-layer BEM.

Why this module exists
----------------------
:func:`tensorbem.geometry3d.icosphere` builds a geodesic sphere whose
*vertices* lie on the sphere while the *panels* are flat triangles inside
it.  For a Laplace problem whose exact solution is smooth on the sphere
(e.g. the concentric spherical-shell benchmark ``BEM-SPHERE-SHELL-ELEC``),
the flat-panel approximation displaces the surface by the triangle sagitta,
an ``O(h**2)`` geometric error.  When the sought potential is a difference
of two ``O(1)`` single-layer contributions (as in the mid-gap potential of
the spherical capacitor), that per-surface faceting error is amplified and
dominates the discretization error, capping the convergence at ``O(h**2)``
with a large prefactor (m30338: 1.35% mid-gap error at 1280 panels/surface
against a 1% tolerance).

This module provides the exact *radial projection* of the flat-panel
quadrature onto the sphere.  For a panel plane at distance ``d`` from the
sphere center, the radial projection ``q -> R q/|q|`` has the exact area
Jacobian

    dS_sphere = (R**2 * d / |q|**3) dS_plane,

so the projected rule

    q' = R q / |q|,      w' = w R**2 d / |q|**3

places every quadrature point on the sphere and integrates constants
exactly over the spherical panel (the weight sum is the spherical panel
area).  The collocation point is the radial projection of the flat
centroid, and the self-influence integral is evaluated by polar-sector
quadrature in the tangent plane, where the ``1/r`` singularity is
removable (the projected integrand is smooth at the collocation point).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .kernels3d import (
    _FOUR_PI,
    _polar_sectors_batch,
    duffy_quadrature_batch,
    leggauss,
)

FloatArray = NDArray[np.float64]

#: Relative tolerance for the "vertices lie on the sphere" check.
_ON_SPHERE_RTOL = 1.0e-8


def _validate_panel_stack(v0: FloatArray, v1: FloatArray, v2: FloatArray) -> None:
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    if v0.ndim != 2 or v0.shape[1] != 3 or v1.shape != v0.shape or v2.shape != v0.shape:
        raise ValueError("v0, v1, and v2 must all have shape (F, 3)")
    if v0.shape[0] == 0:
        raise ValueError("at least one triangle is required")
    if not (
        np.isfinite(v0).all() and np.isfinite(v1).all() and np.isfinite(v2).all()
    ):
        raise ValueError("triangle vertices must all be finite")
    if np.any(
        np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) <= 0.0
    ):
        raise ValueError("triangles must be non-degenerate")


def _validate_radius(radius: float) -> float:
    if isinstance(radius, (bool, np.bool_)) or not isinstance(
        radius, (int, float, np.integer, np.floating)
    ):
        raise ValueError("radius must be a positive finite number")
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be a positive finite number")
    return radius


def _plane_distance(v0: FloatArray, v1: FloatArray, v2: FloatArray) -> FloatArray:
    """Distance of each panel plane from the origin (shape ``(F,)``)."""
    normal = np.cross(v1 - v0, v2 - v0)
    normal_norm = np.linalg.norm(normal, axis=1)
    return np.abs(np.einsum("ij,ij->i", v0, normal)) / normal_norm


def _check_on_sphere(
    v0: FloatArray, v1: FloatArray, v2: FloatArray, radius: float
) -> None:
    for name, vertices in (("v0", v0), ("v1", v1), ("v2", v2)):
        deviation = np.abs(np.linalg.norm(vertices, axis=1) - radius)
        if np.any(deviation > _ON_SPHERE_RTOL * radius):
            raise ValueError(
                f"{name} vertices must lie on the sphere of radius {radius} "
                f"(max deviation {deviation.max():.3e})"
            )


def spherical_panel_centroids(
    v0: FloatArray, v1: FloatArray, v2: FloatArray, radius: float
) -> FloatArray:
    """Radial projection of the flat panel centroids onto the sphere.

    Returns the collocation points ``(F, 3)``: the flat centroid
    ``(v0+v1+v2)/3`` lies in the panel plane at distance ``d`` from the
    origin and is projected to ``R c/|c|`` on the sphere.
    """
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    _validate_panel_stack(v0, v1, v2)
    radius = _validate_radius(radius)
    _check_on_sphere(v0, v1, v2, radius)
    centroid = (v0 + v1 + v2) / 3.0
    centroid_norm = np.linalg.norm(centroid, axis=1)
    if np.any(centroid_norm <= 0.0):
        raise ValueError("panel plane passes through the sphere center")
    return radius * centroid / centroid_norm[:, None]


def spherical_panel_quadrature(
    v0: FloatArray,
    v1: FloatArray,
    v2: FloatArray,
    radius: float,
    order: int = 8,
) -> tuple[FloatArray, FloatArray]:
    """Radially projected Duffy quadrature on spherical panels.

    The Duffy rule on the flat triangle (points ``q``, weights ``w``) is
    pushed through the radial projection ``q' = R q/|q|`` with the exact
    area Jacobian ``R**2 d/|q|**3`` (``d`` = panel-plane distance from the
    origin).  Returns ``(points, weights)`` of shape
    ``(F, order**2, 3)`` and ``(F, order**2)``; every point satisfies
    ``|points| == radius`` and ``weights.sum(axis=1)`` is the spherical
    panel area (constants integrate exactly).
    """
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    _validate_panel_stack(v0, v1, v2)
    radius = _validate_radius(radius)
    _check_on_sphere(v0, v1, v2, radius)
    d = _plane_distance(v0, v1, v2)
    points, weights = duffy_quadrature_batch(v0, v1, v2, order=order)
    point_norm = np.linalg.norm(points, axis=2)
    projected = radius * points / point_norm[..., None]
    projected_weights = weights * (radius * radius * d[:, None] / point_norm**3)
    return projected, projected_weights


def integrate_single_layer_spherical_self_batch(
    vertices: FloatArray,
    radius: float,
    order: int = 64,
    rho_order: int = 16,
    panel_chunk: int = 32,
) -> FloatArray:
    """Self single-layer integrals over spherical panels (batched).

    ``vertices`` has shape ``(F, 3, 3)`` (e.g. ``mesh.vertices[mesh.faces]``).
    For panel ``i`` with flat centroid ``c`` and projected collocation point
    ``c' = R c/|c|``, computes

        S_ii = int_{T_i^sph} G(c', y) dS
             = (1/4pi) int_0^{2pi} int_0^{rho_max(phi)}
                 R**2 d rho / (|c + rho e(phi)|**3 |c' - Phi(c + rho e)|)
                 d rho d phi,

    where ``Phi`` is the radial projection and ``d`` the panel-plane
    distance.  The integrand is smooth at ``rho = 0`` (it tends to
    ``R/d``), so the ``1/r`` singularity is removable and plain Gauss
    quadrature is used in both ``rho`` and ``phi`` (polar sectors about the
    centroid, the same sector decomposition as the flat-panel rule).
    Returns ``F`` self integrals.
    """
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (3, 3):
        raise ValueError("vertices must have shape (F, 3, 3)")
    if points.shape[0] == 0:
        raise ValueError("vertices must contain at least one triangle")
    if not np.isfinite(points).all():
        raise ValueError("vertices must all be finite")
    radius = _validate_radius(radius)
    _check_on_sphere(points[:, 0], points[:, 1], points[:, 2], radius)
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise ValueError("order must be an integer >= 2")
    if order < 2:
        raise ValueError("order must be an integer >= 2")
    if isinstance(rho_order, (bool, np.bool_)) or not isinstance(
        rho_order, (int, np.integer)
    ):
        raise ValueError("rho_order must be an integer >= 2")
    if rho_order < 2:
        raise ValueError("rho_order must be an integer >= 2")
    if isinstance(panel_chunk, (bool, np.bool_)) or not isinstance(
        panel_chunk, (int, np.integer)
    ):
        raise ValueError("panel_chunk must be an integer >= 1")
    if int(panel_chunk) < 1:
        raise ValueError("panel_chunk must be an integer >= 1")

    v0 = points[:, 0]
    v1 = points[:, 1]
    v2 = points[:, 2]
    d = _plane_distance(v0, v1, v2)
    centroid = points.mean(axis=1)
    centroid_norm = np.linalg.norm(centroid, axis=1)
    if np.any(centroid_norm <= 0.0):
        raise ValueError("panel plane passes through the sphere center")
    collocation = radius * centroid / centroid_norm[:, None]
    radius2 = radius * radius

    rho_nodes, rho_weights = leggauss(int(rho_order))
    chunk = int(panel_chunk)
    count = points.shape[0]
    out = np.empty(count, dtype=float)
    for start in range(0, count, chunk):
        stop = min(start + chunk, chunk + start)
        weights, extent, direction = _polar_sectors_batch(
            points[start:stop], int(order), with_direction=True
        )
        c = centroid[start:stop]
        cp = collocation[start:stop]
        dd = d[start:stop]
        # rho_jk = 0.5 * extent_k * (t_j + 1)  ->  (C, 3*order, rho_order)
        rho = 0.5 * extent[:, :, None] * (rho_nodes[None, None, :] + 1.0)
        q = c[:, None, None, :] + rho[:, :, :, None] * direction[:, :, None, :]
        q_norm = np.linalg.norm(q, axis=3)
        projected = radius * q / q_norm[..., None]
        distance = np.linalg.norm(cp[:, None, None, :] - projected, axis=3)
        integrand = (
            radius2 * dd[:, None, None] * rho
            / (q_norm**3 * distance)
        )
        radial = np.einsum("ckj,j->ck", integrand, rho_weights)
        out[start:stop] = (
            np.einsum("ck,ck->c", weights * 0.5 * extent, radial) / _FOUR_PI
        )
    return out


def assemble_single_layer_spherical(
    mesh,
    radius: float,
    quadrature_order: int = 8,
    self_order: int = 64,
    rho_order: int = 16,
) -> FloatArray:
    """Full single-layer matrix for a closed surface of spherical panels.

    ``mesh`` is a :class:`tensorbem.geometry3d.TriangleMesh` whose vertices
    all lie on the sphere of ``radius`` centered at the origin (e.g.
    :func:`tensorbem.geometry3d.icosphere`).  Off-diagonal entries use the
    radially projected Duffy rule; the diagonal uses the exact polar-sector
    self integral.  For a closed surface the row sums equal the interior
    potential of a unit density, which is ``radius`` for a sphere -- a
    built-in consistency check.
    """
    faces = mesh.faces
    v0 = mesh.vertices[faces[:, 0]]
    v1 = mesh.vertices[faces[:, 1]]
    v2 = mesh.vertices[faces[:, 2]]
    panel_count = mesh.panel_count
    collocation = spherical_panel_centroids(v0, v1, v2, radius)
    points, weights = spherical_panel_quadrature(
        v0, v1, v2, radius, order=quadrature_order
    )
    single = np.empty((panel_count, panel_count), dtype=float)
    for index, target in enumerate(collocation):
        delta = target[None, None, :] - points
        distances = np.linalg.norm(delta, axis=2)
        single[index] = np.sum(weights / (_FOUR_PI * distances), axis=1)
    single[np.diag_indices(panel_count)] = integrate_single_layer_spherical_self_batch(
        mesh.vertices[faces], radius, order=self_order, rho_order=rho_order
    )
    return single
