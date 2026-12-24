#!/usr/bin/env python3
"""Benchmark: 2-D impedance cylinder acoustic scattering.

Verifies the TensorBEM Helmholtz impedance BC solver against the exact
Hankel-series solution for a circular cylinder with specific-impedance
boundary condition dp/dn + i*eta*k*p = 0.

Usage:
    python run.py [--a RADIUS] [--ka KA] [--eta IMPEDANCE] [--panels N] [--json FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import jv, yv, hankel1

# Add TensorBEM to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import (
    solve_helmholtz_impedance,
    assemble_helmholtz_single_layer,
    assemble_helmholtz_double_layer,
)

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def exact_hankel_series(
    ka: float,
    eta: float,
    kr: float,
    theta: float,
    n_max: int = 80,
) -> complex:
    """Exact scattered pressure from Hankel series for impedance BC.

    A_n = -(-i)^n * [J_n'(ka) + i*eta*ka*J_n(ka)] / [H_n^(1)'(ka) + i*eta*ka*H_n^(1)(ka)]
    p_s(r, theta) = sum_{n=-inf}^{inf} A_n H_n^(1)(kr) exp(i n theta)
    """
    def Jn_prime(n: int, x: float) -> float:
        return 0.5 * (jv(n - 1, x) - jv(n + 1, x))

    def Hn1_prime(n: int, x: float) -> complex:
        h1_n1 = hankel1(n - 1, x)
        h1_np1 = hankel1(n + 1, x)
        return 0.5 * (h1_n1 - h1_np1)

    result = 0j
    for n in range(-n_max, n_max + 1):
        Jn = jv(n, ka)
        Jn_p = Jn_prime(n, ka)
        Hn1_at_ka = hankel1(n, ka)
        Hn1_p_at_ka = Hn1_prime(n, ka)
        An = -((-1j) ** n) * (Jn_p + 1j * eta * ka * Jn) / (Hn1_p_at_ka + 1j * eta * ka * Hn1_at_ka)
        Hn1_at_kr = hankel1(n, kr)
        result += An * Hn1_at_kr * np.exp(1j * n * theta)
    return result


def far_field_from_bem_matrices(
    mesh,
    result,
    wavenumber: float,
    impedance: float,
    observation_points: list[tuple[float, float]],
    angle_labels: list[str],
) -> dict[str, complex]:
    """Compute far-field scattered pressure from BEM solution using assembled matrices.

    phi_s(x) = integral_{Gamma} [G_k(x, y) dphi/dn(y) - phi(y) dG_k/dn_y(x, y)] ds(y)
    where dphi/dn = -i*eta*k*phi on the boundary (impedance BC).
    """
    results = {}
    for i, (x, y) in enumerate(observation_points):
        x_obs = np.array([[x, y]])

        # Assemble single-layer and double-layer matrices for the observation point
        S = assemble_helmholtz_single_layer(mesh, wavenumber, targets=x_obs, panel_nodes=12)
        H = assemble_helmholtz_double_layer(mesh, wavenumber, targets=x_obs, panel_nodes=12)

        # phi_s(y) = phi_total(y) - phi_I(y) on the boundary
        direction = np.array([np.cos(0.0), np.sin(0.0)])
        phi_I_y = np.exp(1j * wavenumber * (mesh.centers @ direction))
        phi_s_y = result.total_potential - phi_I_y

        # dphi_s/dn(y) = -i*eta*k*phi_s(y) - dphi_I/dn(y)
        dphi_I_dn_y = 1j * wavenumber * np.sum(direction * mesh.normals, axis=1) * phi_I_y
        dphi_s_dn = -1j * impedance * wavenumber * phi_s_y - dphi_I_dn_y

        # phi_s(x) = sum_j [G_k * dphi_s/dn - phi_s * dG_k/dn_y]
        # S[0, j] = integral G_k(x, y_j) ds(y_j)
        # H[0, j] = integral dG_k/dn_y(x, y_j) ds(y_j)
        # So: phi_s(x) = sum_j [S[0, j] * dphi_s_dn[j] - H[0, j] * phi_s_y[j]]
        # But TensorBEM uses opposite sign convention for double-layer
        ps_bem = np.dot(S[0], dphi_s_dn) + np.dot(H[0], phi_s_y)
        results[angle_labels[i]] = complex(ps_bem)

    return results


def run_benchmark(
    a: float = 0.1,
    ka: float = 1.0,
    eta: float = 0.5,
    panels: int = 1024,
    panel_nodes: int = 12,
    k_rad_m: float = 10.0,
    angles_deg: list[int] | None = None,
) -> dict:
    """Run the impedance cylinder benchmark."""
    if angles_deg is None:
        angles_deg = [0, 90, 180]
    angles_rad = [math.radians(d) for d in angles_deg]

    # Compute wavenumber and observation radius
    k = ka / a  # k = ka / a
    r_obs = k_rad_m / k  # r_obs = k_rad_m / k

    # Create circular cylinder mesh
    mesh = regular_polygon(panel_count=panels, radius=a)

    # Solve Helmholtz problem with impedance BC
    result = solve_helmholtz_impedance(
        mesh=mesh,
        wavenumber=k,
        impedance=eta,
        incident_angle=0.0,
        panel_nodes=panel_nodes,
        chief_points="auto",
    )

    # Compute exact Hankel series solution
    kr_obs = k * r_obs  # kr = k * r_obs = ka * (r_obs/a) = ka * 10

    exact_values = {}
    for i, theta_deg in enumerate(angles_deg):
        theta_rad = angles_rad[i]
        ps_exact = exact_hankel_series(ka, eta, kr_obs, theta_rad)
        exact_values[f"theta_{theta_deg}"] = {
            "complex": ps_exact,
            "magnitude": abs(ps_exact),
        }

    # Compute BEM far-field using assembled matrices
    obs_points = [(r_obs * math.cos(t), r_obs * math.sin(t)) for t in angles_rad]
    angle_labels = [f"theta_{d}" for d in angles_deg]
    bem_values = far_field_from_bem_matrices(mesh, result, k, eta, obs_points, angle_labels)

    # Compute relative errors
    errors = {}
    for theta_deg in angles_deg:
        key = f"theta_{theta_deg}"
        exact_mag = exact_values[key]["magnitude"]
        bem_mag = abs(bem_values[key])
        rel_error = abs(bem_mag - exact_mag) / exact_mag if exact_mag > 0 else float("inf")
        errors[key] = {
            "exact_magnitude": exact_mag,
            "bem_magnitude": bem_mag,
            "relative_error": rel_error,
        }

    # Determine pass/fail
    rel_tol = 0.02  # 2% tolerance
    max_error = max(e["relative_error"] for e in errors.values())
    passed = max_error <= rel_tol

    return {
        "params": {
            "a": a,
            "ka": ka,
            "eta": eta,
            "panels": panels,
            "panel_nodes": panel_nodes,
            "k_rad_m": k_rad_m,
            "angles_deg": angles_deg,
        },
        "exact": exact_values,
        "bem": {k: {"complex": v, "magnitude": abs(v)} for k, v in bem_values.items()},
        "errors": errors,
        "tolerance": rel_tol,
        "max_relative_error": max_error,
        "passed": bool(passed),
        "condition_number": result.condition_number,
        "boundary_residual": result.boundary_relative_residual,
    }


def main():
    parser = argparse.ArgumentParser(description="2-D impedance cylinder acoustic scattering benchmark")
    parser.add_argument("--a", type=float, default=0.1, help="Cylinder radius (m)")
    parser.add_argument("--ka", type=float, default=1.0, help="Dimensionless wavenumber ka")
    parser.add_argument("--eta", type=float, default=0.5, help="Dimensionless impedance")
    parser.add_argument("--panels", type=int, default=1024, help="Number of panels")
    parser.add_argument("--panel-nodes", type=int, default=12, help="Gauss-Legendre order per panel")
    parser.add_argument("--k-rad-m", type=float, default=10.0, help="Observation radius in meters (k*r)")
    parser.add_argument("--angles", type=int, nargs="+", default=[0, 90, 180], help="Observation angles in degrees")
    parser.add_argument("--json", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()

    results = run_benchmark(
        a=args.a,
        ka=args.ka,
        eta=args.eta,
        panels=args.panels,
        panel_nodes=args.panel_nodes,
        k_rad_m=args.k_rad_m,
        angles_deg=args.angles,
    )

    # Print results
    print(f"=== BEM-2D-ACOUSTIC-IMPED-CYL Benchmark ===")
    print(f"Parameters: a={args.a}m, ka={args.ka}, eta={args.eta}, panels={args.panels}")
    print(f"Observation radius: r = {args.k_rad_m * args.a / args.ka:.4f}m (kr = {args.ka * 10:.1f})")
    print()

    for theta_deg in args.angles:
        key = f"theta_{theta_deg}"
        err = results["errors"][key]
        status = "PASS" if err["relative_error"] <= results["tolerance"] else "FAIL"
        print(f"  theta={theta_deg:3d}deg: exact={err['exact_magnitude']:.6f}, "
              f"BEM={err['bem_magnitude']:.6f}, rel_err={err['relative_error']:.4f} [{status}]")

    print()
    print(f"Max relative error: {results['max_relative_error']:.4f}")
    print(f"Tolerance: {results['tolerance']}")
    print(f"Verdict: {'PASS' if results['passed'] else 'FAIL'}")
    print(f"Condition number: {results['condition_number']:.3e}")
    print(f"Boundary residual: {results['boundary_residual']:.3e}")

    # Write JSON output
    if args.json:
        output = {}
        for key, val in results.items():
            if key in ("exact", "bem", "errors"):
                output[key] = {}
                for subkey, subval in val.items():
                    output[key][subkey] = {}
                    for k2, v2 in subval.items():
                        if isinstance(v2, complex):
                            output[key][subkey][k2] = {"real": v2.real, "imag": v2.imag}
                        else:
                            output[key][subkey][k2] = v2
            else:
                output[key] = val

        with open(args.json, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults written to {args.json}")

    return 0 if results["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
