"""Stub for free_surface_solver3d - 3D free-surface BEM solver.

This module is a minimal stub to satisfy imports. The actual 3D solver
implementation is not available in this repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = np.ndarray
ComplexArray = np.ndarray


@dataclass(frozen=True)
class Diffraction3DResult:
    """Solution of one 3-D deep-water wave-diffraction problem."""
    total_potential: ComplexArray
    scattered_potential: ComplexArray
    incident_potential: ComplexArray
    incident_normal_velocity: ComplexArray
    source_density: ComplexArray
    excitation_force: ComplexArray
    reflection_coefficient: complex = 0.0
    transmission_coefficient: complex = 0.0
    energy_balance_error: float = 0.0
    condition_number: float = 1.0
    relative_residual: float = 0.0
    wavenumber: float = 0.0
    amplitude: float = 1.0
    wave_angle: float = 0.0


@dataclass(frozen=True)
class Radiation3DResult:
    """Solution of one 3-D deep-water wave-radiation problem."""
    total_potential: ComplexArray
    source_density: ComplexArray
    added_mass: FloatArray
    damping: FloatArray
    excitation_force: ComplexArray = None
    relative_residual: float = 0.0
    wavenumber: float = 0.0
    direction: int = 0


def solve_diffraction_3d(*args, **kwargs):
    """Stub: 3D diffraction solver not implemented."""
    raise NotImplementedError(
        "solve_diffraction_3d is not implemented. "
        "The free_surface_solver3d module is a stub."
    )


def solve_radiation_3d(*args, **kwargs):
    """Stub: 3D radiation solver not implemented."""
    raise NotImplementedError(
        "solve_radiation_3d is not implemented. "
        "The free_surface_solver3d module is a stub."
    )


def kochin_function_3d(*args, **kwargs):
    """Stub: Kochin function not implemented."""
    raise NotImplementedError(
        "kochin_function_3d is not implemented."
    )


def assemble_free_surface_operators_3d(*args, **kwargs):
    """Stub: Free-surface operators not implemented."""
    raise NotImplementedError(
        "assemble_free_surface_operators_3d is not implemented."
    )


def _auto_chief_points_3d(*args, **kwargs):
    """Stub: Auto chief points not implemented."""
    raise NotImplementedError(
        "_auto_chief_points_3d is not implemented."
    )


def far_field_damping_matrix_3d(*args, **kwargs):
    """Stub: Far-field damping not implemented."""
    raise NotImplementedError(
        "far_field_damping_matrix_3d is not implemented."
    )
