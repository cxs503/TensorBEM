#!/usr/bin/env python3
"""BEM-2D-ACOUSTIC-SOFT-CYL benchmark runner.

Solves the 2-D exterior Helmholtz Dirichlet problem for a soft circular
cylinder using the indirect single-layer boundary integral formulation,
then compares the far-field scattered pressure magnitude against the
exact Hankel-series solution.

Usage:
    python run.py [--a RADIUS] [--ka KA] [--panels N] [--bc DIRICHLET] [--json FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Ensure the TensorBEM package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorbem.geometry import PanelMesh, regular_polygon
from tensorbem.helmholtz import assemble_helmholtz_single_layer


def generate_circle_mesh(radius: float, n_panels: int) -> PanelMesh:
    """Generate a flat-faceted circular mesh with n_panels constant panels."""
    return regular_polygon(n_panels, radius)


def _bessel_n(x: float, n: int) -> tuple[float, float]:
    """Compute J_n(x) and Y_n(x) using scipy, handling underflow."""
    from scipy.special import jv, yv
    jn = float(jv(n, x))
    yn = float(yv(n, x))
    # Handle underflow: if yn is inf or -inf, return 0
    if not math.isfinite(yn):
        yn = 0.0
    return jn, yn


def _hankel1_n(x: float, n: int) -> tuple[float, float]:
    """Compute H_n^{(1)}(x) = J_n(x) + i*Y_n(x)."""
    jn, yn = _bessel_n(x, n)
    return jn, yn


def hankel_exact_scattered(ka: float, r_over_a: float, theta: float, n_terms: int = 200) -> complex:
    """Exact scattered pressure for soft cylinder via Hankel series.

    p_s(r, theta) / p0 = sum_{n=-inf}^{inf} A_n * H_n^{(1)}(k*r) * e^{i*n*theta}
    where A_n = -i^n * J_n(ka) / H_n^{(1)}(ka)  (Dirichlet BC)

    Using even symmetry: A_{-n} = A_n * (-1)^n, and H_{-n}^{(1)} = (-1)^n H_n^{(1)}
    so the sum becomes: A_0 * H_0^{(1)}(kr) + 2 * sum_{n=1}^{inf} A_n * H_n^{(1)}(kr) * cos(n*theta)
    """
    kr = ka * r_over_a
    result = 0.0j
    
    # Pre-compute A_n for all n (only up to where J_n(ka) is significant)
    an_coeffs = []
    for n in range(n_terms):
        jn_ka, _ = _bessel_n(ka, n)
        h1n_ka_re, h1n_ka_im = _hankel1_n(ka, n)
        h1n_ka = h1n_ka_re + 1.0j * h1n_ka_im
        
        # Skip terms where H_n^{(1)}(ka) is negligible or NaN
        if not math.isfinite(abs(h1n_ka)) or abs(h1n_ka) < 1e-15:
            an_coeffs.append(0.0j)
            continue
        
        # Compute i^n using modular arithmetic to avoid floating-point issues
        i_pow = complex(0, 1) ** (n % 4)
        an = -i_pow * jn_ka / h1n_ka
        an_coeffs.append(an)
    
    # Compute the sum
    for n in range(n_terms):
        if abs(an_coeffs[n]) < 1e-15:
            continue
        h1n_kr_re, h1n_kr_im = _hankel1_n(kr, n)
        h1n_kr = h1n_kr_re + 1.0j * h1n_kr_im
        
        if not math.isfinite(abs(h1n_kr)):
            continue
        
        if n == 0:
            result += an_coeffs[n] * h1n_kr
        else:
            result += 2.0 * an_coeffs[n] * h1n_kr * math.cos(n * theta)
    
    return result


def solve_dirichlet_helmholtz(mesh: PanelMesh, k: float, incident_angle: float,
                                panel_nodes: int = 12) -> tuple[NDArray, NDArray]:
    """Solve the 2-D exterior Helmholtz Dirichlet problem using single-layer formulation.

    p_s(x) = integral_S G_k(x,y) * sigma(y) ds(y)
    On boundary: V_k * sigma = -p_incident

    Returns:
        sigma: surface density on panels
        total_potential: total potential at panel centers
    """
    # Assemble single-layer matrix V_k
    V = assemble_helmholtz_single_layer(mesh, k, panel_nodes=panel_nodes)

    # Incident potential at panel centers
    centers = mesh.centers
    incident = np.exp(1.0j * k * (centers[:, 0] * math.cos(incident_angle) +
                                   centers[:, 1] * math.sin(incident_angle)))

    # RHS: -p_incident (Dirichlet BC: p_total = 0 => p_s = -p_inc on boundary)
    rhs = -incident

    # Solve V * sigma = rhs
    sigma = np.linalg.solve(V, rhs)

    # Total potential at panel centers
    total = V @ sigma + incident

    return sigma, total


def evaluate_far_field(mesh: PanelMesh, sigma: NDArray, k: float,
                        r: float, theta: float) -> complex:
    """Evaluate scattered pressure at far-field point (r, theta).

    p_s(r, theta) = integral_S G_k(r_hat*r, y) * sigma(y) ds(y)
    """
    x_obs = np.array([r * math.cos(theta), r * math.sin(theta)])
    S = assemble_helmholtz_single_layer(mesh, k, targets=x_obs[None, :], panel_nodes=12)
    return complex(S[0] @ sigma)


def run_benchmark(a: float, ka: float, n_panels: int, bc: str = "dirichlet",
                   output_json: str | None = None) -> dict:
    """Run the full benchmark and return results."""
    k = ka / a  # wavenumber
    r_far = 10.0 * a  # far-field radius

    # Generate mesh
    mesh = generate_circle_mesh(a, n_panels)

    # Solve BEM
    sigma, total_potential = solve_dirichlet_helmholtz(
        mesh, k, incident_angle=0.0, panel_nodes=12
    )

    # Check boundary condition residual
    bc_residual = np.max(np.abs(total_potential))

    # Evaluate at three angles
    angles_deg = [0, 90, 180]
    angles_rad = [math.radians(t) for t in angles_deg]

    got = {}
    ref = {}
    rel_errors = {}

    for theta_deg, theta_rad in zip(angles_deg, angles_rad):
        # BEM result
        p_s_bem = evaluate_far_field(mesh, sigma, k, r_far, theta_rad)
        got[f"theta_{theta_deg}"] = {
            "magnitude": float(np.abs(p_s_bem)),
            "real": float(p_s_bem.real),
            "imag": float(p_s_bem.imag),
        }

        # Exact Hankel series
        p_s_exact = hankel_exact_scattered(ka, r_far / a, theta_rad, n_terms=200)
        ref[f"theta_{theta_deg}"] = {
            "magnitude": float(np.abs(p_s_exact)),
            "real": float(p_s_exact.real),
            "imag": float(p_s_exact.imag),
        }

        # Relative error
        if np.abs(p_s_exact) > 1e-15:
            rel_errors[f"theta_{theta_deg}"] = float(
                np.abs(np.abs(p_s_bem) - np.abs(p_s_exact)) / np.abs(p_s_exact)
            )
        else:
            rel_errors[f"theta_{theta_deg}"] = float(np.abs(np.abs(p_s_bem)))

    # Worst-case relative error
    worst_rel_error = max(rel_errors.values())

    result = {
        "ka": ka,
        "a": a,
        "n_panels": n_panels,
        "k": k,
        "r_far": r_far,
        "bc": bc,
        "boundary_residual": float(bc_residual),
        "got": got,
        "ref": ref,
        "rel_error": rel_errors,
        "worst_rel_error": worst_rel_error,
    }

    if output_json:
        with open(output_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results written to {output_json}")

    return result


def main():
    parser = argparse.ArgumentParser(description="BEM-2D-ACOUSTIC-SOFT-CYL benchmark")
    parser.add_argument("--a", type=float, default=0.1, help="Cylinder radius (m)")
    parser.add_argument("--ka", type=float, default=1.0, help="ka product")
    parser.add_argument("--panels", type=int, default=1024, help="Number of panels")
    parser.add_argument("--bc", type=str, default="dirichlet", help="Boundary condition")
    parser.add_argument("--json", type=str, default=None, help="Output JSON file")
    args = parser.parse_args()

    result = run_benchmark(args.a, args.ka, args.panels, args.bc, args.json)

    print(f"\nBenchmark: BEM-2D-ACOUSTIC-SOFT-CYL")
    print(f"  ka = {result['ka']}, panels = {result['n_panels']}")
    print(f"  Boundary residual: {result['boundary_residual']:.2e}")
    print(f"\n  Angle | BEM | Exact | Rel Error")
    for theta_deg in [0, 90, 180]:
        key = f"theta_{theta_deg}"
        print(f"  {theta_deg:3d}° | {result['got'][key]['magnitude']:.6f} | "
              f"{result['ref'][key]['magnitude']:.6f} | "
              f"{result['rel_error'][key]:.4%}")
    print(f"\n  Worst relative error: {result['worst_rel_error']:.4%}")


if __name__ == "__main__":
    main()
