"""Shape-derivative tests for the constant-panel Laplace BEM operator.

Anchor: ``GAP-BEM-ADJOINT-GEOM-GRAD`` (P1).  Both levels are pinned against
central differences of the same discretised quantities: the *operator* level
(panel metric Jacobians, the singularity-removed self term, ``dS/dv`` /
``dD/dv``) and the assembled *functional* gradient ``added_mass_gradient``,
which is additionally checked against the exact homogeneity identity
``dA = 3 A`` along uniform scaling.

History: until 2026-12-06 the two adjoint terms of the assembled gradient and
the sign of ``potential_sensitivity_directional`` were wrong (direction cosine
-0.22 against the difference, ``A`` instead of ``3 A`` along scaling).  The
tests of that time carried an unconditional ``xfail`` and pinned the defect
magnitude; both are gone, the gradient is asserted.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from tensorbem import shape_gradient as sg
from tensorbem.geometry3d import TriangleMesh, icosphere
from tensorbem.solver3d import (
    assemble_surface_matrices,
    integrate_single_layer_triangle_self_batch,
)

ORDER = 8
STEP = 1e-6
# Relative perturbation of the mesh extent for the functional gradient; the
# best step of the sweep has to clear the tolerance.
FD_STEPS = (1e-4, 1e-5, 1e-6)
GRADIENT_TOL = 1e-8
MODES = ("surge", "sway", "heave")


def stretched_icosphere(subdivisions: int, factors) -> TriangleMesh:
    base = icosphere(subdivisions)
    return TriangleMesh(base.vertices * np.asarray(factors, dtype=float), base.faces)


SHAPES = {
    "icosphere(0)": icosphere(0),
    "icosphere(1)": icosphere(1),
    "ellipsoid(1.6,1.0,0.7)": stretched_icosphere(1, (1.6, 1.0, 0.7)),
}
SHAPE_IDS = list(SHAPES)


@functools.lru_cache(maxsize=None)
def gradient(shape: str, mode: str) -> sg.AddedMassGradient:
    return sg.added_mass_gradient(SHAPES[shape], dof=mode, quadrature_order=ORDER)


@functools.lru_cache(maxsize=None)
def differences(shape: str, mode: str) -> dict:
    """Central-difference gradient of ``added_mass_value`` for every step."""
    mesh = SHAPES[shape]
    return {step: sg.finite_difference_gradient(mesh, mode, 1.0, ORDER, step=step)[1]
            for step in FD_STEPS}


def scaling_direction(mesh: TriangleMesh) -> np.ndarray:
    return mesh.vertices - mesh.vertices.mean(axis=0)


# -- operator level ----------------------------------------------------------
def test_panel_metric_derivatives_match_finite_differences():
    vertices = SHAPES["icosphere(0)"].vertices[SHAPES["icosphere(0)"].faces]
    for panel in range(len(vertices)):
        _area, _normal, d_area, d_normal = sg.panel_metric_derivatives(vertices[panel])
        for local in range(3):
            for axis in range(3):
                plus = vertices[panel].copy()
                plus[local, axis] += STEP
                minus = vertices[panel].copy()
                minus[local, axis] -= STEP
                a_p, n_p, _, _ = sg.panel_metric_derivatives(plus)
                a_m, n_m, _, _ = sg.panel_metric_derivatives(minus)
                assert abs(d_area[local][axis] - (a_p - a_m) / (2 * STEP)) <= 1e-9 * abs(a_p)
                assert np.max(
                    np.abs(d_normal[local][:, axis] - (n_p - n_m) / (2 * STEP))
                ) <= 1e-8


def test_self_single_layer_matches_production_analytic_term():
    mesh = SHAPES["icosphere(0)"]
    vertices = mesh.vertices[mesh.faces]
    reference = integrate_single_layer_triangle_self_batch(vertices)
    for panel in range(mesh.panel_count):
        value, derivative = sg.self_single_layer(vertices[panel], ORDER)
        assert abs(value - reference[panel]) <= 7.7e-04 * abs(reference[panel])
        assert len(derivative) == 3


def test_quadrature_operator_matches_production_assembly():
    mesh = SHAPES["icosphere(1)"]
    single_ref, double_ref = assemble_surface_matrices(mesh, quadrature_order=ORDER)
    single, double = sg.assemble_quadrature_operators(mesh, order=ORDER)
    assert np.max(np.abs(single - single_ref)) <= 1e-3 * np.max(np.abs(single_ref))
    assert np.max(np.abs(double - double_ref)) <= 1e-2 * np.max(np.abs(double_ref))
    # the row-sum identity is the diagnostic that the sign convention matched
    assert np.max(np.abs(double.sum(axis=1) + 0.5)) < 1e-3


def test_operator_derivatives_match_finite_differences():
    mesh = SHAPES["icosphere(0)"]
    terms = sg.mesh_terms(mesh, ORDER)
    for vertex in (0, 4):
        d_single, d_double = sg.vertex_operator_derivative(mesh, vertex, order=ORDER)
        # the mesh terms may be built once and shared between vertices
        cached = sg.vertex_operator_derivative(mesh, vertex, order=ORDER, terms=terms)
        assert np.array_equal(cached[0], d_single) and np.array_equal(cached[1], d_double)
        for axis in range(3):
            plus = mesh.vertices.copy()
            plus[vertex, axis] += STEP
            minus = mesh.vertices.copy()
            minus[vertex, axis] -= STEP
            s_p, d_p = sg.assemble_quadrature_operators(TriangleMesh(plus, mesh.faces), ORDER)
            s_m, d_m = sg.assemble_quadrature_operators(TriangleMesh(minus, mesh.faces), ORDER)
            fd_single = (s_p - s_m) / (2 * STEP)
            fd_double = (d_p - d_m) / (2 * STEP)
            assert np.max(np.abs(d_single[:, :, axis] - fd_single)) <= 1e-6 * np.max(np.abs(fd_single))
            assert np.max(np.abs(d_double[:, :, axis] - fd_double)) <= 1e-6 * np.max(np.abs(fd_double))


@pytest.mark.parametrize("subdivisions", [0, 1])
def test_potential_sensitivity_matches_finite_differences(subdivisions):
    mesh = icosphere(subdivisions)
    direction = scaling_direction(mesh)
    analytic = sg.potential_sensitivity_directional(mesh, direction, dof=0, quadrature_order=ORDER)
    h = STEP * float(np.max(np.linalg.norm(direction, axis=1)))

    def potentials(scale: float) -> np.ndarray:
        moved = TriangleMesh(mesh.vertices + scale * direction, mesh.faces)
        single, double = sg.assemble_quadrature_operators(moved, ORDER)
        return np.linalg.solve(
            0.5 * np.eye(moved.panel_count) - double, single @ (-moved.normals[:, 0])
        )

    agreement = sg.gradient_agreement(analytic, (potentials(h) - potentials(-h)) / (2 * h))
    assert agreement["direction_cosine"] > 1.0 - 1e-9, agreement
    assert agreement["relative_error"] < 1e-8, agreement


# -- functional level --------------------------------------------------------
def test_added_mass_value_matches_analytic_half_volume():
    values = [sg.added_mass_value(icosphere(n), dof="surge", quadrature_order=ORDER)
              for n in (1, 2)]
    analytic = 0.5 * 4.0 / 3.0 * np.pi
    assert abs(values[-1] - analytic) / analytic < 0.05
    assert abs(values[1] - analytic) < abs(values[0] - analytic)


def test_assembled_gradient_is_translation_invariant():
    result = gradient("icosphere(0)", "surge")
    assert np.max(np.abs(result.gradient.sum(axis=0))) < 1e-10
    assert np.linalg.norm(result.gradient) > 0.0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", SHAPE_IDS)
def test_added_mass_gradient_matches_finite_differences(shape, mode):
    """The adjoint gradient is the difference of the discretised functional.

    The best step of the sweep has to clear the tolerance, and the direction
    cosine has to be one to rounding: a single step can sit on the rounding
    floor, and a gradient of the right size along a slightly wrong direction
    is the failure mode the homogeneity identity cannot see.
    """
    analytic = gradient(shape, mode)
    agreements = {step: sg.gradient_agreement(analytic.gradient, fd)
                  for step, fd in differences(shape, mode).items()}
    best = min(agreements, key=lambda step: agreements[step]["relative_error"])
    print(f"\n{shape} {mode}: " + "  ".join(
        f"step {step:.0e} rel {agreement['relative_error']:.2e} "
        f"cos {agreement['direction_cosine']:+.12f}" for step, agreement in agreements.items()))
    assert agreements[best]["relative_error"] < GRADIENT_TOL, (best, agreements[best])
    assert agreements[best]["direction_cosine"] > 1.0 - 1e-9, agreements[best]
    # and the verdict does not hinge on one lucky step
    for agreement in agreements.values():
        assert agreement["relative_error"] < 1e-4
        assert agreement["direction_cosine"] > 1.0 - 1e-6


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", SHAPE_IDS)
def test_added_mass_gradient_is_homogeneous_of_degree_three(shape, mode):
    """Exact identity, no difference involved: ``A`` is homogeneous of degree 3.

    Scaling every vertex about the centroid by ``1 + t`` scales the added mass
    by ``(1 + t)^3``, so the gradient contracted with the scaling direction is
    ``3 A``.  Before 2026-12-06 this returned ``A``: the weight term gave its
    correct ``2 A`` and the two adjoint terms, both of the wrong sign, ``-A``
    where ``+A`` is right.
    """
    result = gradient(shape, mode)
    mesh = SHAPES[shape]
    measured = float(np.sum(result.gradient * scaling_direction(mesh)))
    exact = 3.0 * result.value
    assert measured > 0 and exact > 0
    assert abs(measured - exact) / exact < 1e-10, (measured, exact)


def test_gradient_refuses_large_meshes():
    with pytest.raises(ValueError):
        sg.added_mass_gradient(icosphere(3), dof="surge")


def test_rotational_modes_are_not_claimed():
    with pytest.raises(ValueError):
        sg.added_mass_gradient(SHAPES["icosphere(0)"], dof=3)
    with pytest.raises(ValueError):
        sg.added_mass_gradient(SHAPES["icosphere(0)"], dof="heave-yaw")


# -- implementation pins: the shortcuts are the plain formulas, to the last bit
def test_component_cross_products_are_bitwise_np_cross():
    rng = np.random.default_rng(20261206)
    for _ in range(200):
        a, b = rng.normal(size=3), rng.normal(size=3)
        assert np.array_equal(np.array(sg._cross3(a, b)), np.cross(a, b))
    left, right = rng.normal(size=(50, 4, 3)), rng.normal(size=(50, 4, 3))
    assert np.array_equal(sg._cross(left, right), np.cross(left, right))


def test_batched_self_term_is_the_single_panel_term():
    """One pass over the mesh is ``self_single_layer`` panel by panel, bit for bit."""
    for name in ("icosphere(0)", "ellipsoid(1.6,1.0,0.7)"):
        mesh = SHAPES[name]
        vertices = mesh.vertices[mesh.faces]
        values, grads = sg.self_single_layer_terms(vertices, ORDER)
        for panel in range(mesh.panel_count):
            value, derivative = sg.self_single_layer(vertices[panel], ORDER)
            assert values[panel] == value
            assert np.array_equal(grads[panel], np.array(derivative))


def test_quadrature_rules_are_cached_and_read_only():
    xi, eta, weights = sg.unit_triangle_rule(ORDER)
    assert sg.unit_triangle_rule(ORDER) is sg.unit_triangle_rule(ORDER)
    assert sg.line_rule(ORDER) is sg.line_rule(ORDER)
    assert abs(weights.sum() - 0.5) < 1e-15
    assert abs(sg.line_rule(ORDER)[1].sum() - 1.0) < 1e-15
    for array in (xi, eta, weights, *sg.line_rule(ORDER)):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 0.0
