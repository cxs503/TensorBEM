"""The shared gradient-comparison kit on the adjoint shape gradient.

``gradcheck_kit.py`` is the same file under ``tests/`` of every tensor-series
repository.  TensorBEM is NumPy-only and its gradient is a hand-derived
adjoint, so there is no autograd gradient here: the kit supplies the
independent reference -- a central difference with a step relative to each
component, swept over decades -- to the same ``added_mass_value`` the adjoint
differentiates, and a deliberately wrong gradient is shown not to pass.

Torch is only the array container the kit is written against; without it the
case is skipped, and ``tests/test_shape_gradient.py`` covers the gradient
without the kit.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gradcheck_kit import fd_sweep, format_sweep  # noqa: E402
from tensorbem import shape_gradient as sg  # noqa: E402
from tensorbem.geometry3d import TriangleMesh, icosphere  # noqa: E402

ORDER = 8
TOL = 1e-6
SWEEP = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
FACES = icosphere(0).faces


def added_mass_of(vertices: "torch.Tensor") -> "torch.Tensor":
    """``added_mass_value`` (surge) as a function of the vertex tensor."""
    mesh = TriangleMesh(vertices.detach().numpy(), FACES)
    value = sg.added_mass_value(mesh, dof="surge", quadrature_order=ORDER)
    return torch.tensor(value, dtype=torch.float64)


@pytest.fixture(scope="module")
def case():
    mesh = icosphere(0)
    result = sg.added_mass_gradient(mesh, dof="surge", quadrature_order=ORDER)
    return torch.tensor(mesh.vertices, dtype=torch.float64), torch.tensor(result.gradient)


def test_adjoint_gradient_clears_the_kit_sweep(case):
    vertices, adjoint = case
    sweep = fd_sweep(added_mass_of, vertices, adjoint, steps=SWEEP)
    best = min(sweep.values())
    print(f"\nadjoint gradient vs kit central difference: {format_sweep(sweep)}")
    assert best < TOL
    # the smallest step sits on the rounding floor: a single-step comparison
    # at that step would have been noise
    assert sweep[SWEEP[-1]] >= 100.0 * best


def test_a_wrong_gradient_does_not_clear_the_sweep(case):
    vertices, adjoint = case
    perturbed = adjoint + 1e-3 * torch.roll(adjoint, 1, dims=0)
    sweep = fd_sweep(added_mass_of, vertices, perturbed, steps=(1e-4, 1e-5, 1e-6))
    print(f"\ngradient perturbed by 1e-3: {format_sweep(sweep)}")
    assert min(sweep.values()) > TOL
