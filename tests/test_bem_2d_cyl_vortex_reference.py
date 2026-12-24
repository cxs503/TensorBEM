"""Regression test: BEM-2D-CYL-VORTEX reference values must satisfy no-penetration.

Background (m34968, BENCH-BEM-2D-CYL-VORTEX)
---------------------------------------------
The benchmark grades the exterior Laplace BEM velocity field around a circular
cylinder (radius ``a`` at the origin) carrying an external point vortex
(circulation ``Gamma`` at ``(d, 0)``, ``d = 3a``) against the Milne-Thomson
image-system closed form.  The boundary condition is no-penetration
(``dphi/dn = 0``) on the cylinder.

The *design-spec* image system was

    vortex Gamma at (d,0) + image -Gamma at (a^2/d,0)
    + uniform stream U_y = Gamma/(2 pi d).

That three-term system is **physically incorrect** for the no-penetration
boundary: the added uniform stream makes the radial velocity on the cylinder

    v_r = -U_y sin(theta),   max|v_r| = U_y = Gamma/(2 pi d) ~= 5.3e-2,

i.e. it violates no-penetration.  The Milne-Thomson circle theorem
(Theoretical Hydrodynamics, 1968, Ch. 4) gives the image system as the **TWO
VORTICES ALONE**:

    w(z) = -(i Gamma/2pi) log(z - d) + (i Gamma/2pi) log(z - a^2/d) + const,

which satisfies no-penetration to machine precision and has a quiescent
(dipole, ``1/r^2``) far field, consistent with "otherwise quiescent fluid".

This test pins the *corrected* reference values so a future regression that
silently restores the design-spec (three-term) values is caught:

* the two-vortex image system satisfies no-penetration on the cylinder;
* the three-vortex (uniform-stream) system violates no-penetration;
* the reference values in ``case.json`` match the two-vortex closed form at
  the probe points (FAILS with the design-spec values, PASSES with the
  corrected values).

The test is closed-form only (no BEM solve), so it is fast and independent of
the solver.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[0]
CASE = REPO_ROOT / "benchmarks" / "BEM-2D-CYL-VORTEX" / "case.json"

# Case parameters (mirror of case.json; kept local so the physics checks do
# not depend on the case file being present).
A = 1.0
D = 3.0
GAMMA = 1.0
PROBES = [(2.0, 0.5), (0.0, 2.0), (-2.0, 0.5), (2.0, -0.5)]


def _vortex_velocity(points, gamma, xi, yi):
    """Cartesian velocity ``(u, v)`` of a point vortex of circulation ``gamma``
    at ``(xi, yi)`` (counter-clockwise positive)."""
    pts = np.asarray(points, dtype=float)
    dx = pts[:, 0] - xi
    dy = pts[:, 1] - yi
    r2 = dx * dx + dy * dy
    u = -gamma * dy / (2.0 * math.pi * r2)
    v = gamma * dx / (2.0 * math.pi * r2)
    return np.column_stack((u, v))


def two_vortex_velocity(points):
    """Corrected Milne-Thomson image system: two vortices, no uniform stream."""
    return _vortex_velocity(points, GAMMA, D, 0.0) + _vortex_velocity(
        points, -GAMMA, A * A / D, 0.0
    )


def three_vortex_velocity(points):
    """Design-spec image system: two vortices + uniform stream U_y=Gamma/(2 pi d)."""
    return two_vortex_velocity(points) - np.array(
        [0.0, GAMMA / (2.0 * math.pi * D)]
    )


def _radial_velocity_on_cylinder(vel_fn, n=721):
    """Max |v_r| of ``vel_fn`` on the cylinder |z|=a."""
    th = np.linspace(0.0, 2.0 * math.pi, n)
    z = A * np.column_stack((np.cos(th), np.sin(th)))
    uv = vel_fn(z)
    r_hat = z / A
    return float(np.max(np.abs(np.sum(uv * r_hat, axis=1))))


def test_two_vortex_image_system_satisfies_no_penetration():
    """The corrected (two-vortex) image system is a no-penetration solution."""
    max_vr = _radial_velocity_on_cylinder(two_vortex_velocity)
    assert max_vr < 1e-10, f"two-vortex system penetrates the cylinder: max|v_r|={max_vr}"


def test_three_vortex_design_spec_violates_no_penetration():
    """The design-spec (three-term, uniform-stream) system violates no-penetration.

    Documents *why* the design-spec reference values are physically wrong: the
    added uniform stream drives a radial velocity of magnitude U_y on the
    cylinder, so it cannot be the solution of the no-penetration problem the
    BEM solves.
    """
    max_vr = _radial_velocity_on_cylinder(three_vortex_velocity)
    u_y = GAMMA / (2.0 * math.pi * D)
    # The violation is O(U_y), not a round-off artefact.
    assert max_vr > 0.5 * u_y, (
        f"expected the design-spec system to violate no-penetration at O(U_y)={u_y}, "
        f"got max|v_r|={max_vr}"
    )


def test_reference_values_match_two_vortex_closed_form():
    """The case.json reference values must be the two-vortex closed form.

    This is the discriminating regression: it FAILS with the design-spec
    (three-term) reference values and PASSES with the corrected (two-vortex)
    values, because the two systems give different probe-point speeds.
    """
    case = json.loads(CASE.read_text())
    ref = [float(row["value"]) for row in case["ref"]]
    assert len(ref) == len(PROBES)

    pts = np.asarray(PROBES, dtype=float)
    uv = two_vortex_velocity(pts)
    closed = np.linalg.norm(uv, axis=1)

    for (x, y), rv, cv in zip(PROBES, ref, closed):
        rel = abs(cv - rv) / abs(cv)
        assert rel < 1e-6, (
            f"reference value at ({x},{y}) = {rv} does not match the "
            f"two-vortex closed form {cv} (rel {rel:.3e}); the reference "
            f"values must be the no-penetration (two-vortex) image system"
        )


def test_reference_values_are_not_the_design_spec_values():
    """Guard against silently restoring the design-spec (three-term) values.

    The design-spec values are the three-vortex closed form; assert the case
    reference values are *not* those (they violate no-penetration).
    """
    case = json.loads(CASE.read_text())
    ref = [float(row["value"]) for row in case["ref"]]
    pts = np.asarray(PROBES, dtype=float)
    uv3 = three_vortex_velocity(pts)
    closed3 = np.linalg.norm(uv3, axis=1)
    for rv, cv3 in zip(ref, closed3):
        rel = abs(cv3 - rv) / abs(cv3)
        assert rel > 1e-3, (
            f"reference value {rv} matches the design-spec (three-term) "
            f"closed form {cv3}; those values violate no-penetration and "
            f"must not be used"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
