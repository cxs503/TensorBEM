"""Regression test: closed-cylinder SWAY zero-frequency added mass (m32967).

Root-cause record for BEM-CYL-SWAY-DEEP (round 1 FAIL, A22/(rho*V)=0.777 vs
the "displaced-mass" reference 1.0):

The benchmark mesh is a *closed* vertical cylinder (side panels + a flat bottom
cap at z = -h).  For this geometry the zero-frequency (long-wave, rigid-lid)
SWAY added mass is NOT the 2-D "displaced mass" 1.0: the finite-draft bottom
cap lets the flow turn around the lower edge, so the added mass is reduced to

    A22(0) / (rho * V) ~= 0.815   at  h/a = 3,  V = pi*a^2*h,

which is reproduced by two independent routes:

  * the frequency-domain Kelvin BEM (:func:`solve_radiation_3d`) at ka -> 0;
  * the doubled-body spectral-limit method
    (:func:`tensorbem.added_mass_limit.added_mass_limit`,
    ``limit="zero_frequency"``), which reflects the hull in z=0 and solves the
    exact infinite-fluid Neumann problem for the closed doubled body.

The "displaced-mass" value 1.0 (Newman 1977 sec 7.5; Faltinsen 1990;
MacCamy & Fuchs 1954) applies to a *bottom-mounted* (monopile) cylinder whose
wetted surface is the side only and whose radiation field separates vertically
into a 2-D problem; it is recovered by the closed-cylinder mesh only in the
infinite-draft limit h/a -> inf (A(0)/(rho*V) -> 0.96 at h/a=30, -> 1.0 as
h/a -> inf).

This test pins the closed-cylinder value so a future "fix" that silently
replaces the reference with 1.0 (or a solver change that forces the 2-D limit
on a finite-draft closed body) is caught.

NOTE on the mesh: the single-ring benchmark mesh (n panels around the
circumference, no subdivision along the draft) has "tall" side panels whose
aspect ratio ~= h/(2*pi*a/n) is ~30 at n=64; on that mesh the BEM under-reads
the added mass by ~5% (0.778 vs 0.827).  The test therefore uses a *stretched*
mesh (n_circ x n_vert) on which the BEM and the doubled-body limit agree to
<2%, which is the mesh the benchmark must use to report the physics honestly.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensorbem import solve_radiation_3d
from tensorbem.added_mass_limit import added_mass_limit
from tensorbem.geometry3d import WettedHullMesh

RHO = 1025.0
G = 9.80665
RADIUS = 1.0


def _stretched_cylinder_mesh(
    radius: float, draft: float, n_circ: int, n_vert: int
) -> WettedHullMesh:
    """Closed vertical cylinder with n_circ x n_vert side panels + bottom cap."""
    theta = 2.0 * np.pi * np.arange(n_circ) / n_circ
    z_edges = np.linspace(0.0, -draft, n_vert + 1)
    verts = []
    for j in range(n_vert + 1):
        for i in range(n_circ):
            verts.append(
                [radius * np.cos(theta[i]), radius * np.sin(theta[i]), z_edges[j]]
            )
    verts = np.array(verts, dtype=float)
    faces = []
    for j in range(n_vert):
        for i in range(n_circ):
            inext = (i + 1) % n_circ
            a = j * n_circ + i
            b = j * n_circ + inext
            c = (j + 1) * n_circ + inext
            d = (j + 1) * n_circ + i
            faces.append([a, c, b])  # side tri 1 (outward)
            faces.append([a, d, c])  # side tri 2 (outward)
    center = len(verts)
    verts = np.vstack([verts, [0.0, 0.0, -draft]])
    for i in range(n_circ):
        inext = (i + 1) % n_circ
        a = n_vert * n_circ + i
        b = n_vert * n_circ + inext
        faces.append([center, b, a])  # bottom cap (downward)
    return WettedHullMesh(verts, np.array(faces, dtype=np.int64))


def test_closed_cylinder_sway_zero_frequency_matches_doubled_body() -> None:
    """BEM at ka->0 and the doubled-body limit agree on the closed cylinder."""
    mesh = _stretched_cylinder_mesh(RADIUS, 3.0, n_circ=32, n_vert=8)
    V = math.pi * RADIUS**2 * 3.0

    # Route 1: frequency-domain BEM at a very small ka (near the rigid-lid limit).
    ka = 0.001
    nu = ka / RADIUS
    omega = math.sqrt(G * nu)
    bem = solve_radiation_3d(
        mesh, nu, modes=[1], density=RHO, gravity=G, chief_points="auto"
    )
    a22_bem = bem.added_mass[0, 0] / (RHO * V)

    # Route 2: doubled-body zero-frequency (rigid-wall) spectral limit.
    dbl = added_mass_limit(mesh, "zero_frequency", density=RHO, modes=[1])
    a22_dbl = dbl.added_mass_matrix[0, 0] / (RHO * V)

    # Both routes must agree on the closed-cylinder value (~0.815), NOT 1.0.
    assert a22_bem == pytest.approx(a22_dbl, rel=0.02)
    assert a22_bem == pytest.approx(0.815, rel=0.03)
    # The "displaced-mass" 1.0 is the bottom-mounted / infinite-draft limit and
    # must NOT be silently claimed for this finite-draft closed body.
    assert abs(a22_bem - 1.0) > 0.10


def test_closed_cylinder_sway_approaches_unity_in_infinite_draft() -> None:
    """The 1.0 limit is recovered as h/a -> inf (bottom-mounted geometry)."""
    # A long closed cylinder (h/a=30, stretched mesh) is within ~4% of the
    # 2-D displaced mass, confirming the reference is the infinite-draft limit.
    mesh = _stretched_cylinder_mesh(RADIUS, 30.0, n_circ=16, n_vert=8)
    V = math.pi * RADIUS**2 * 30.0
    dbl = added_mass_limit(mesh, "zero_frequency", density=RHO, modes=[1])
    a22_dbl = dbl.added_mass_matrix[0, 0] / (RHO * V)
    assert a22_dbl > 0.90  # long-draft closed body approaches the 2-D limit
