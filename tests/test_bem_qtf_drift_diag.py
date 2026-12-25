"""Regression test for BEM-QTF-DRIFT-DIAG (m35219).

Round-1 (m35201) defect: the runner computed BOTH the reference and the "got"
diagonal QTF with ``tensorbem.cylinder_qtf.pair_integrals`` -- a function
graded against itself (rel_error = 0.0 by construction) -- and never invoked
the 3-D BEM solver.

This test pins the fix: the diagonal QTF must be produced by the *real*
3-D free-surface BEM solver (:func:`solve_diffraction_3d`) and land within a
loose tolerance of the independent MacCamy-Fuchs closed form.  It fails if the
solver is a stub (raises) or returns only the incident potential (zero
scattered field), and passes once the BEM route is live.

Kept fast: a single moderate-mesh solve (~30 s) at one ka value.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorbem.cylinder_qtf import pair_integrals
from tensorbem.drift import bottom_mounted_cylinder_mesh, panel_surface_gradient
from tensorbem.free_surface_solver3d import solve_diffraction_3d
from tensorbem.qtf_drift import _resolve_normals, waterline_elevations

G = 9.80665
A = 1.0
KA = 0.4


def _bem_diag_qtf(ka: float, n_theta: int, n_z: int, method: str = "nodal") -> dict:
    k = ka / A
    depth = 12.0 / k
    mesh = bottom_mounted_cylinder_mesh(A, depth, n_theta=n_theta, n_z=n_z)
    res = solve_diffraction_3d(mesh, k, wave_angle=0.0, amplitude=1.0)
    normals = _resolve_normals(mesh)
    areas = np.asarray(mesh.areas, dtype=float)
    phi = np.asarray(res.total_potential, dtype=np.complex128)
    grad = panel_surface_gradient(mesh, phi, method=method)
    grad = grad - np.einsum("pi,pi->p", grad, normals)[:, None] * normals
    grad_dot = np.sum(grad * np.conj(grad), axis=1)
    i1 = complex(np.sum(grad_dot * areas * normals[:, 0]))
    elev = waterline_elevations(mesh, phi, wavenumber=float(k), gravity=G)
    i2 = complex(
        np.sum(elev["elevation"] * np.conj(elev["elevation"])
               * elev["lengths"] * elev["normals"][:, 0])
    )
    t_total = 0.25 * i1 - 0.25 * G * i2
    return {
        "T_xx": float(t_total.real),
        "abs_T_xx": float(abs(t_total)),
        "scattered_norm": float(np.linalg.norm(res.scattered_potential)),
        "incident_norm": float(np.linalg.norm(res.incident_potential)),
    }


@pytest.fixture(scope="module")
def bem_result():
    """One shared BEM solve (the expensive part) for the whole module."""
    return _bem_diag_qtf(KA, 24, 8)


def test_bem_solver_produces_real_scattered_field(bem_result):
    """The BEM solve must return a non-trivial scattered potential.

    Fails if the solver is a stub (NotImplementedError) or if it returns only
    the incident Airy wave (zero diffraction).
    """
    r = bem_result
    assert r["scattered_norm"] > 0.05 * r["incident_norm"], (
        f"scattered field too small: {r['scattered_norm']:.3e} vs "
        f"incident {r['incident_norm']:.3e} -- solver did not solve diffraction"
    )


def test_bem_diag_qtf_matches_closed_form_loose(bem_result):
    """The BEM diagonal QTF must land within a loose band of the closed form.

    Anti-tautology pin: a real BEM solution approaches the MacCamy-Fuchs value
    from a *different* route, so the error is non-zero but bounded.  A
    tautological (pair_integrals-graded-against-itself) value would sit at
    exactly 0.0 error and would not exercise the BEM solver at all.
    """
    r = bem_result
    ref = pair_integrals(KA, KA, radius=A, gravity=G, n_theta=512, m_max=14).qtf_surge
    rel = abs(r["abs_T_xx"] - abs(ref)) / abs(ref)
    # Loose band: a moderate mesh is not expected to be tight, but a
    # broken/absent BEM route would blow far outside it (or raise).
    assert rel < 0.5, f"BEM diagonal QTF rel error {rel:.3f} exceeds 0.5"
    # And it must not be the exact closed-form value (the round-1 tautology).
    assert rel > 0.0, "BEM QTF equals the closed form to machine precision (tautology)"
