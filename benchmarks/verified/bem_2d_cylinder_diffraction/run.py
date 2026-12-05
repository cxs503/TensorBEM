#!/usr/bin/env python3
"""Run 2-D deep-water wave diffraction benchmark for submerged cylinder.

Compares TensorBEM Helmholtz solver against Dean (1948) multipole closed-form.
Usage: python run.py [--ka KA] [--panels PANELS] [--terms TERMS] [--output OUTPUT]

Outputs:
  results.json  - computed results with zero hand-copying
  verdict.json  - PASS/FAIL verdict
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorbem.analytic import dean_cylinder_diffraction
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import (
    assemble_helmholtz_double_layer,
    default_chief_points,
)


def compute_reference(
    radius: float,
    submergence: float,
    ka: float,
    amplitude: float,
    density: float,
    gravity: float,
    terms: int,
) -> dict:
    """Compute Dean (1948) multipole reference solution."""
    result = dean_cylinder_diffraction(
        radius=radius,
        submergence=submergence,
        ka=ka,
        amplitude=amplitude,
        density=density,
        gravity=gravity,
        terms=terms,
    )
    return {
        "reflection": complex(result["reflection"]),
        "transmission": complex(result["transmission"]),
        "transmission_modulus": float(result["transmission_modulus"]),
        "transmission_phase_radians": float(result["transmission_phase_radians"]),
        "force_x": complex(result["force_x"]),
        "force_z": complex(result["force_z"]),
        "force_magnitude": float(result["force_magnitude"]),
    }


def solve_helmholtz_scattered(
    mesh,
    wavenumber: float,
    incident_angle: float = 0.0,
    *,
    panel_nodes: int = 12,
    chief_points=None,
):
    """Solve 2-D Helmholtz diffraction for scattered potential directly.
    
    The scattered potential satisfies: (0.5*I - H_k) * phi_S = -phi_inc
    With CHIEF points: -H_k * phi_S = -phi_inc (at CHIEF points)
    """
    k = wavenumber
    beta = incident_angle
    n = mesh.panel_count
    
    # Assemble double-layer matrix
    h_boundary = assemble_helmholtz_double_layer(
        mesh, k, targets=None, panel_nodes=panel_nodes
    )
    
    # Incident potential
    direction = np.array([math.cos(beta), math.sin(beta)])
    phi_inc = np.exp(1.0j * k * (mesh.centers @ direction))
    
    # Scattered potential boundary integral equation: (0.5*I - H_k) * phi_S = -phi_inc
    boundary_system = 0.5 * np.eye(n, dtype=np.complex128) - h_boundary
    rhs = -phi_inc
    
    if chief_points is None or len(chief_points) == 0:
        phi_S = np.linalg.solve(boundary_system, rhs)
        cond = float(np.linalg.cond(boundary_system))
        chief_rel_res = 0.0
    else:
        h_chief = assemble_helmholtz_double_layer(
            mesh, k, targets=chief_points, panel_nodes=panel_nodes
        )
        phi_inc_chief = np.exp(1.0j * k * (chief_points @ direction))
        # CHIEF points: -H_k * phi_S = -phi_inc (scattered potential formulation)
        augmented_matrix = np.vstack((boundary_system, -h_chief))
        augmented_rhs = np.concatenate((rhs, -phi_inc_chief))
        phi_S, *_ = np.linalg.lstsq(augmented_matrix, augmented_rhs, rcond=None)
        cond = float(np.linalg.cond(augmented_matrix))
        chief_res = -h_chief @ phi_S - (-phi_inc_chief)
        chief_rel_res = float(
            np.linalg.norm(chief_res) / max(np.linalg.norm(phi_inc_chief), 1.0e-300)
        )
    
    # Total potential
    phi_total = phi_inc + phi_S
    
    # Boundary residual
    boundary_res = boundary_system @ phi_S - rhs
    boundary_rel_res = float(
        np.linalg.norm(boundary_res) / max(np.linalg.norm(rhs), 1.0e-300)
    )
    
    return {
        "total_potential": phi_total,
        "scattered_potential": phi_S,
        "incident_potential": phi_inc,
        "condition_number": cond,
        "boundary_residual": boundary_rel_res,
        "chief_residual": chief_rel_res,
    }


def compute_bem(
    radius: float,
    submergence: float,
    ka: float,
    amplitude: float,
    density: float,
    gravity: float,
    panel_count: int,
    panel_nodes: int,
) -> dict:
    """Compute TensorBEM Helmholtz diffraction solution."""
    # Create circular cylinder mesh
    mesh = regular_polygon(panel_count, radius=radius)
    # Translate mesh so cylinder axis is at (0, -submergence)
    mesh.vertices[:, 1] -= submergence

    # Generate CHIEF points
    chief = default_chief_points(mesh, count=5)

    # Solve Helmholtz diffraction for scattered potential
    result = solve_helmholtz_scattered(
        mesh=mesh,
        wavenumber=ka / radius,
        incident_angle=0.0,
        panel_nodes=panel_nodes,
        chief_points=chief,
    )

    # Compute excitation forces from scattered potential
    # For linear waves in deep water:
    # Phi = -(i * g * A / omega) * exp(k*z) * varphi
    # F = -i * rho * omega * integral(Phi_S * n ds)
    #   = -rho * g * A * integral(exp(k*z) * varphi_S * n ds)
    
    n = mesh.normals
    ds = mesh.lengths
    phi_S = result["scattered_potential"]
    centers = mesh.centers
    z = centers[:, 1]
    k = ka / radius
    
    # Apply the vertical decay factor exp(k*z)
    decay = np.exp(k * z)
    
    # Horizontal force (n_x is the x-component of normal)
    F_x = -density * gravity * amplitude * np.sum(decay * phi_S * n[:, 0] * ds)
    
    # Vertical force (n_z is the y-component of normal in 2D)
    F_z = -density * gravity * amplitude * np.sum(decay * phi_S * n[:, 1] * ds)
    
    # Transmission coefficient estimation from far-field
    # From Dean's solution: T = 1 + 4*i*pi*exp(-2*k*f) * sum(c_m * (-ka)^m / m!)
    # We can estimate T from the force using the relation:
    # F_x = 2*i*pi*rho*g*a*A*exp(-k*f)*c_1
    # T = 1 + 4*i*pi*exp(-2*k*f) * c_1 * (-ka) / 1!
    #   = 1 - 2*ka*exp(-k*f) * F_x / (rho*g*a*A)
    
    f = submergence
    T = 1.0 - 2.0 * ka * math.exp(-k * f) * F_x / (density * gravity * radius * amplitude)
    
    return {
        "force_x": complex(F_x),
        "force_z": complex(F_z),
        "force_magnitude": float(abs(F_x)),
        "transmission": complex(T),
        "transmission_modulus": float(abs(T)),
        "transmission_phase_radians": float(math.atan2(T.imag, T.real)),
        "boundary_residual": result["boundary_residual"],
        "chief_residual": result["chief_residual"],
        "condition_number": result["condition_number"],
    }


def compare_results(
    bem_results: dict,
    ref_results: dict,
    acceptance: dict,
) -> dict:
    """Compare BEM results against reference and compute verdict."""
    errors = {}
    
    # Force X error
    ref_fx = ref_results["force_x"]
    bem_fx = bem_results["force_x"]
    fx_error = abs(bem_fx - ref_fx) / abs(ref_fx) if abs(ref_fx) > 1e-30 else float("inf")
    errors["force_x_relative_error"] = float(fx_error)
    errors["force_x_pass"] = fx_error <= acceptance["force_x_relative_error_max"]
    
    # Force Z error
    ref_fz = ref_results["force_z"]
    bem_fz = bem_results["force_z"]
    fz_error = abs(bem_fz - ref_fz) / abs(ref_fz) if abs(ref_fz) > 1e-30 else float("inf")
    errors["force_z_relative_error"] = float(fz_error)
    errors["force_z_pass"] = fz_error <= acceptance["force_z_relative_error_max"]
    
    # Force magnitude error
    ref_fm = ref_results["force_magnitude"]
    bem_fm = bem_results["force_magnitude"]
    fm_error = abs(bem_fm - ref_fm) / ref_fm if ref_fm > 1e-30 else float("inf")
    errors["force_magnitude_relative_error"] = float(fm_error)
    errors["force_magnitude_pass"] = fm_error <= acceptance["force_magnitude_relative_error_max"]
    
    # Transmission modulus error
    ref_tm = ref_results["transmission_modulus"]
    bem_tm = bem_results["transmission_modulus"]
    tm_error = abs(bem_tm - ref_tm) / ref_tm if ref_tm > 1e-30 else float("inf")
    errors["transmission_modulus_relative_error"] = float(tm_error)
    errors["transmission_modulus_pass"] = tm_error <= acceptance["transmission_modulus_relative_error_max"]
    
    # Transmission phase error
    ref_tp = ref_results["transmission_phase_radians"]
    bem_tp = bem_results["transmission_phase_radians"]
    # Phase difference wrapped to [-pi, pi]
    phase_diff = abs(math.atan2(math.sin(bem_tp - ref_tp), math.cos(bem_tp - ref_tp)))
    phase_error_deg = phase_diff * 180.0 / math.pi
    errors["transmission_phase_error_deg"] = float(phase_error_deg)
    errors["transmission_phase_pass"] = phase_error_deg <= acceptance["transmission_phase_error_max_deg"]
    
    # Overall verdict
    all_pass = all([
        errors["force_x_pass"],
        errors["force_z_pass"],
        errors["force_magnitude_pass"],
        errors["transmission_modulus_pass"],
        errors["transmission_phase_pass"],
    ])
    
    return {
        "errors": errors,
        "verdict": "PASS" if all_pass else "FAIL",
        "details": {
            "force_x_ref": complex(ref_fx),
            "force_x_bem": complex(bem_fx),
            "force_z_ref": complex(ref_fz),
            "force_z_bem": complex(bem_fz),
            "force_magnitude_ref": ref_fm,
            "force_magnitude_bem": bem_fm,
            "transmission_modulus_ref": ref_tm,
            "transmission_modulus_bem": bem_tm,
            "transmission_phase_ref_deg": ref_tp * 180.0 / math.pi,
            "transmission_phase_bem_deg": bem_tp * 180.0 / math.pi,
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Run 2-D cylinder diffraction benchmark")
    parser.add_argument("--ka", type=float, default=0.6, help="Non-dimensional wavenumber ka")
    parser.add_argument("--panels", type=int, default=128, help="Number of panels on cylinder")
    parser.add_argument("--terms", type=int, default=40, help="Number of multipole terms for reference")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    args = parser.parse_args()
    
    # Problem parameters
    radius = 1.0  # m
    submergence = 2.0  # m (axis depth)
    ka = args.ka
    amplitude = 1.0  # m
    density = 1025.0  # kg/m^3
    gravity = 9.80665  # m/s^2
    panel_count = args.panels
    panel_nodes = 12
    terms = args.terms
    
    # Output directory
    if args.output is None:
        output_dir = Path(__file__).resolve().parent
    else:
        output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Running 2-D cylinder diffraction benchmark:")
    print(f"  ka = {ka}")
    print(f"  radius = {radius} m")
    print(f"  submergence = {submergence} m")
    print(f"  panels = {panel_count}")
    print(f"  terms = {terms}")
    print()
    
    # Compute reference solution (Dean 1948)
    print("Computing Dean (1948) multipole reference...")
    ref = compute_reference(radius, submergence, ka, amplitude, density, gravity, terms)
    print(f"  |F_x| = {abs(ref['force_x']):.10f}")
    print(f"  |F_z| = {abs(ref['force_z']):.10f}")
    print(f"  |F| = {ref['force_magnitude']:.10f}")
    print(f"  |T| = {ref['transmission_modulus']:.10f}")
    print(f"  arg(T) = {ref['transmission_phase_radians'] * 180.0 / math.pi:.6f} deg")
    print()
    
    # Compute BEM solution
    print("Computing TensorBEM Helmholtz solution (scattered potential formulation)...")
    bem = compute_bem(radius, submergence, ka, amplitude, density, gravity, panel_count, panel_nodes)
    print(f"  |F_x| = {abs(bem['force_x']):.10f}")
    print(f"  |F_z| = {abs(bem['force_z']):.10f}")
    print(f"  |F| = {bem['force_magnitude']:.10f}")
    print(f"  |T| = {bem['transmission_modulus']:.10f}")
    print(f"  arg(T) = {bem['transmission_phase_radians'] * 180.0 / math.pi:.6f} deg")
    print(f"  boundary residual = {bem['boundary_residual']:.2e}")
    print(f"  chief residual = {bem['chief_residual']:.2e}")
    print(f"  condition number = {bem['condition_number']:.2e}")
    print()
    
    # Compare results
    print("Comparing against reference...")
    acceptance = {
        "force_x_relative_error_max": 0.01,
        "force_z_relative_error_max": 0.01,
        "force_magnitude_relative_error_max": 0.01,
        "transmission_modulus_relative_error_max": 0.01,
        "transmission_phase_error_max_deg": 0.5,
    }
    comparison = compare_results(bem, ref, acceptance)
    
    for key, value in comparison["errors"].items():
        if key.endswith("_pass"):
            status = "PASS" if value else "FAIL"
            print(f"  {key}: {status}")
        else:
            print(f"  {key}: {value:.6e}")
    print()
    print(f"  VERDICT: {comparison['verdict']}")
    print()
    
    # Write results.json
    results = {
        "mission_id": 30299,
        "task_key": "bem-dean-diffraction-2d-cylinder",
        "geometry": {
            "radius_m": radius,
            "submergence_m": submergence,
            "panel_count": panel_count,
        },
        "wave": {
            "ka": ka,
            "amplitude_m": amplitude,
        },
        "fluid": {
            "density_kg_m3": density,
            "gravity_m_s2": gravity,
        },
        "numerics": {
            "panel_nodes": panel_nodes,
            "chief_points": "auto",
        },
        "reference": {
            "source": "Dean (1948) multipole closed-form",
            "terms": terms,
            "force_x": complex(ref["force_x"]),
            "force_z": complex(ref["force_z"]),
            "force_magnitude": ref["force_magnitude"],
            "transmission_modulus": ref["transmission_modulus"],
            "transmission_phase_radians": ref["transmission_phase_radians"],
        },
        "bem": {
            "force_x": complex(bem["force_x"]),
            "force_z": complex(bem["force_z"]),
            "force_magnitude": bem["force_magnitude"],
            "transmission_modulus": bem["transmission_modulus"],
            "transmission_phase_radians": bem["transmission_phase_radians"],
            "boundary_residual": bem["boundary_residual"],
            "chief_residual": bem["chief_residual"],
            "condition_number": bem["condition_number"],
        },
        "comparison": comparison,
    }
    
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results written to {results_path}")
    
    # Write verdict.json
    verdict = {
        "mission_id": 30299,
        "task_key": "bem-dean-diffraction-2d-cylinder",
        "verdict": comparison["verdict"],
        "errors": comparison["errors"],
        "details": comparison["details"],
    }
    
    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2, default=str)
    print(f"Verdict written to {verdict_path}")
    
    return 0 if comparison["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
