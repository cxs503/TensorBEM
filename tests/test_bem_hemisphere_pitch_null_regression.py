"""Regression test: floating-hemisphere PITCH radiation about its centre.

Background (m32781, BEM-HEMISPHERE-PITCH)
------------------------------------------
The benchmark ``BEM-HEMISPHERE-PITCH`` graded the pitch added mass ``A55``
against the long-wave "displaced-water moment of inertia" reference
``A55/(rho*I55) -> 1``.  That reference is **physically wrong for this
geometry/mode**: on the sphere carrying the wetted hull the outward normal is
radial, ``n = r/a``, so for *any* rotation axis through the centre

    n . (Omega x r) = Omega . (r x n) = 0,

i.e. the pitch normal velocity is identically zero on the wetted surface.  The
body boundary condition is therefore homogeneous and the only solution
compatible with the free-surface and radiation conditions is ``phi = 0``: the
pitch added mass and damping are **exactly zero** (for every frequency), not
the displaced-water moment of inertia.  This is the same analytic fact already
verified in-repo by ``benchmarks/verified/casepool_hulme_rotational_null``
(including a foreign-code Capytaine cross-check).

The "displaced-water moment of inertia" long-wave limit only applies to modes
that actually displace water (non-zero normal velocity); a sphere/hemisphere
rotating about its own centre displaces no water.

This test pins the *correct* solver behaviour so a future regression that
silently makes the rotational block non-zero (e.g. a wrong moment arm, a
transposed cross product, or a shifted rotation centre) is caught:

* the pitch self term ``A55`` (and ``B55``) is small on a coarse mesh and
  **shrinks under refinement** (the residual is pure flat-panel
  discretisation error on the sphere);
* the translational block is *not* null (guard against a silent all-zero
  solve), so the null is selective and not a solver failure.

The test solves the BEM system directly (a few seconds per cell), so it is a
true solver regression test rather than an artefact reader.
"""

from __future__ import annotations

import math

import numpy as np

from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
KA = 0.5
PITCH = 4  # (surge, sway, heave, roll, pitch, yaw)

# Discretisation-error gates.  On the sphere the exact pitch flux is zero, so
# the measured A55/(rho a^5) is pure flat-panel error; it must be small on the
# coarse mesh and strictly smaller on the refined mesh.
COARSE_GATE = 5.0e-2
REFINE_SHRINK = 0.5  # refined residual < 0.5 * coarse residual


def _solve(subdivisions: int):
    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    nu = KA / RADIUS
    omega = math.sqrt(GRAVITY * nu)
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    res = solve_radiation_3d(
        mesh=mesh, nu=nu, modes=[0, 2, 4],
        density=DENSITY, gravity=GRAVITY, operators=ops,
    )
    # result columns follow the requested order [surge, heave, pitch]
    a55 = float(res.added_mass[2, 2])
    b55 = float(res.damping[2, 2])
    a33 = float(res.added_mass[1, 1])
    return a55, b55, a33, omega


def test_pitch_added_mass_is_null_and_shrinks() -> None:
    a55_c, b55_c, a33_c, omega = _solve(2)   # 64 panels
    a55_f, b55_f, a33_f, _ = _solve(3)       # 256 panels

    scale = DENSITY * RADIUS**5
    coarse = max(abs(a55_c), abs(b55_c) / omega) / scale
    fine = max(abs(a55_f), abs(b55_f) / omega) / scale

    # (1) the pitch self term is small on the coarse mesh ...
    assert coarse < COARSE_GATE, coarse
    # (2) ... and shrinks under refinement (discretisation error -> 0).
    assert fine < REFINE_SHRINK * coarse, (coarse, fine)


def test_translational_block_not_null() -> None:
    """Guard against a silent all-zero solve: the null must be selective."""
    a55_c, b55_c, a33_c, omega = _solve(2)
    scale = DENSITY * RADIUS**3
    # heave added mass is O(rho a^3) and clearly non-zero
    assert a33_c / scale > 0.3, a33_c / scale
