"""Regression test for BEM-FINITE-DEPTH-CYL-EXCITATION benchmark.

Tests the submerged circular cylinder heave excitation force in the long-wave
limit against the closed-form reference X_3 = rho*pi*a^2*(1+C_a)*omega^2*A.

Fix (m32224): Original benchmark (m32200) failed because parameters violated
the long-wave limit condition (k*f=1.25 >> 0.1). Fixed by reducing k to 0.001
and increasing depth to 5000m.

Reference:
- Deep-water FK force: F_z = -rho*pi*a^2*omega^2*A*exp(-k*f)
- Total force (FK + added mass): F_z = -rho*pi*a^2*(1+C_a)*omega^2*A*exp(-k*f)
- For k=0.001, f=50, a=0.5, A=0.1, C_a=1:
  F_z_ref = -1.5789 N/m (deep water limit)
  BEM should give |Fz| within 5% of reference.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[1] / "TensorBEM" / "src"
if REPO_ROOT.exists():
    sys.path.insert(0, str(REPO_ROOT))

from tensorbem.finite_depth_diffraction import (
    solve_diffraction_indirect,
    excitation_reference_limit,
)
from tensorbem.geometry import PanelMesh


@pytest.fixture
def cylinder_mesh():
    """Create a submerged circular cylinder mesh."""
    a = 0.5
    submergence = 50.0
    panel_count = 128
    theta = 2.0 * np.pi * np.arange(panel_count) / panel_count
    vertices = np.column_stack((a * np.cos(theta), a * np.sin(theta) - submergence))
    return PanelMesh(vertices)


@pytest.fixture
def params():
    """Benchmark parameters."""
    return {
        "a": 0.5,
        "depth": 5000.0,
        "submergence": 50.0,
        "k": 0.001,
        "A": 0.1,
        "rho": 1025.0,
        "g": 9.80665,
        "Ca": 1.0,
        "panel_count": 128,
    }


def test_heave_excitation_long_wave_limit(cylinder_mesh, params):
    """Test heave excitation force against long-wave closed form.
    
    The long-wave limit (k*a -> 0, k*f -> 0) gives:
    X_3 = rho * pi * a^2 * (1 + C_a) * omega^2 * A
    
    For the benchmark parameters:
    - k*a = 0.0005 < 0.1 (long-wave condition)
    - k*f = 0.05 < 0.1 (body far from free surface)
    - depth = 5000m (deep water limit, k0*h = 5.0)
    
    Expected reference: 1.5789 N/m
    Tolerance: 5%
    """
    a = params["a"]
    depth = params["depth"]
    submergence = params["submergence"]
    k = params["k"]
    A = params["A"]
    rho = params["rho"]
    g = params["g"]
    Ca = params["Ca"]
    
    omega = math.sqrt(k * g)
    
    # Solve diffraction
    result = solve_diffraction_indirect(
        mesh=cylinder_mesh,
        nu=k,
        depth=depth,
        amplitude=A,
        density=rho,
        gravity=g,
        direction=1,
        panel_nodes=8,
    )
    
    # Extract heave excitation force
    Fz = result.excitation_force[1].real
    
    # Calculate reference
    ref_force = excitation_reference_limit(
        radius=a,
        submergence=submergence,
        nu=k,
        amplitude=A,
        density=rho,
        gravity=g,
        added_mass_coefficient=Ca,
    )
    ref_Fz = ref_force.real
    
    # Calculate relative error (using absolute values)
    rel_error = abs(abs(Fz) - abs(ref_Fz)) / abs(ref_Fz)
    
    # Verify
    assert rel_error < 0.05, (
        f"Heave excitation force error {rel_error:.2%} exceeds 5% tolerance. "
        f"Got |Fz| = {abs(Fz):.4f} N/m, ref = {abs(ref_Fz):.4f} N/m"
    )
    
    # Additional checks
    assert abs(result.energy_balance_error) < 0.01, (
        f"Energy balance error {result.energy_balance_error} exceeds 1%"
    )
    assert result.relative_residual < 1e-10, (
        f"Relative residual {result.relative_residual} exceeds 1e-10"
    )


def test_fk_force_deep_water_limit(cylinder_mesh, params):
    """Test that FK force approaches deep-water limit as depth -> infinity.
    
    The FK force in deep water is:
    F_z_FK = -rho * pi * a^2 * omega^2 * A * exp(-k*f)
    
    For k=0.001, f=50:
    F_z_FK_ref = -rho * pi * a^2 * omega^2 * A * exp(-0.05)
               = -1025 * pi * 0.25 * 0.009807 * 0.1 * 0.9512
               = -0.7895 N/m
    """
    a = params["a"]
    depth = params["depth"]
    submergence = params["submergence"]
    k = params["k"]
    A = params["A"]
    rho = params["rho"]
    g = params["g"]
    
    omega = math.sqrt(k * g)
    
    # Compute FK force from incident wave
    from tensorbem.finite_depth_diffraction import incident_wave
    phi_inc, _ = incident_wave(
        cylinder_mesh.centers, cylinder_mesh.normals, k, depth, A, gravity=g, direction=1
    )
    FK_force = -1.0j * omega * rho * ((phi_inc * cylinder_mesh.lengths) @ cylinder_mesh.normals)
    FK_z = FK_force[1].real
    
    # Deep-water FK reference
    FK_ref = -rho * math.pi * a**2 * omega**2 * A * math.exp(-k * submergence)
    
    # For depth=5000, the FK force should be within 3% of deep-water limit
    rel_error = abs(abs(FK_z) - abs(FK_ref)) / abs(FK_ref)
    assert rel_error < 0.03, (
        f"FK force error {rel_error:.2%} exceeds 3% tolerance. "
        f"Got |FK_z| = {abs(FK_z):.4f} N/m, ref = {abs(FK_ref):.4f} N/m"
    )


def test_long_wave_conditions(params):
    """Verify that benchmark parameters satisfy long-wave limit conditions."""
    a = params["a"]
    k = params["k"]
    submergence = params["submergence"]
    depth = params["depth"]
    
    ka = k * a
    kf = k * submergence
    
    assert ka < 0.1, f"k*a = {ka} should be < 0.1 for long-wave limit"
    assert kf < 0.1, f"k*f = {kf} should be < 0.1 for body far from free surface"
    
    # Check deep water limit (k0*h >> 1)
    from tensorbem.finite_depth import finite_depth_wavenumber
    k0 = finite_depth_wavenumber(k, depth)
    assert k0 * depth > 1.0, f"k0*h = {k0*depth} should be > 1 for deep water limit"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# R2 (m32264): original design parameters k=0.025, h=100, f=50.
# The design reference (39.4734 N/m) omits the finite-depth correction and is
# only valid as k*f -> 0.  For k*f = 1.25 the correct reference includes
# sinh(k0*(h-f))/sinh(k0*h) = 0.2612, giving 10.3110 N/m.
# ---------------------------------------------------------------------------

def test_r2_original_params_finite_depth_ref():
    """R2: original design params, corrected finite-depth reference."""
    from tensorbem.finite_depth import finite_depth_wavenumber

    a, depth, sub, k, A, rho, g = 0.5, 100.0, 50.0, 0.025, 0.1, 1025.0, 9.80665
    Ca = 1.0
    omega = math.sqrt(k * g)
    k0 = finite_depth_wavenumber(k, depth)

    panel_count = 128
    theta = 2.0 * np.pi * np.arange(panel_count) / panel_count
    vertices = np.column_stack((a * np.cos(theta), a * np.sin(theta) - sub))
    mesh = PanelMesh(vertices)

    result = solve_diffraction_indirect(
        mesh=mesh, nu=k, depth=depth, amplitude=A,
        density=rho, gravity=g, direction=1, panel_nodes=8,
    )
    Fz = result.excitation_force[1]

    # Corrected reference: long-wave limit with finite-depth factor
    depth_factor = math.sinh(k0 * (depth - sub)) / math.sinh(k0 * depth)
    ref = rho * math.pi * a**2 * (1.0 + Ca) * omega**2 * A * depth_factor

    rel_error = abs(abs(Fz) - ref) / ref
    assert rel_error < 0.05, (
        f"R2 heave excitation error {rel_error:.2%} exceeds 5% tolerance. "
        f"Got |Fz| = {abs(Fz):.4f} N/m, ref = {ref:.4f} N/m"
    )

    # Haskind-Newman reciprocity cross-check
    from tensorbem.finite_depth_diffraction import haskind_excitation_force
    from tensorbem.finite_depth_solver import solve_radiation_indirect
    rad = solve_radiation_indirect(
        mesh, nu=k, depth=depth, direction="heave",
        density=rho, panel_nodes=8, gravity=g,
    )
    Fz_haskind = haskind_excitation_force(
        mesh, rad, nu=k, depth=depth, amplitude=A,
        density=rho, gravity=g, direction=1,
    )
    reciprocity_error = abs(Fz - Fz_haskind) / abs(Fz)
    assert reciprocity_error < 1e-6, (
        f"Haskind-Newman reciprocity violated: {reciprocity_error:.2e}"
    )

    # Design reference (no depth correction) must NOT be used: it is 3.8x too large
    ref_design = rho * math.pi * a**2 * (1.0 + Ca) * omega**2 * A
    assert abs(abs(Fz) - ref_design) / ref_design > 0.5, (
        "BEM unexpectedly matches the uncorrected design reference"
    )
