#!/usr/bin/env python3
"""2-D translating cylinder added-mass convergence study.

Target: added mass per unit span A_11 vs closed-form ρ·π·a².
Meshes: 64 / 128 / 256 constant panels on a circle of radius a.
Criterion: relative error < 1 %.

Outputs (in the working directory):
  verdict.json   – PASS/FAIL per mesh + convergence table
  convergence.png – A_11 vs panel count with the analytical line
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# TensorBEM imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent / "TensorBEM" / "src"))
from tensorbem.geometry import regular_polygon
from tensorbem.solver import solve_laplace_exterior_dirichlet
from tensorbem.analytic import ellipse_added_mass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RADIUS = 1.0          # cylinder radius a
DENSITY = 1.0         # fluid density ρ
VELOCITY = 1.0        # prescribed translation speed U (along +x)
PANELS = [64, 128, 256]

# Analytical added mass for a circular cylinder (ellipse with a=b=R)
# ellipse_added_mass returns (A_x, A_y); for motion along x: A_x = ρ·π·b² = ρ·π·R²
A_EXACT = ellipse_added_mass(RADIUS, RADIUS, DENSITY)[0]  # ρ·π·R²

# ---------------------------------------------------------------------------
# Helper: compute added mass from BEM solution
# ---------------------------------------------------------------------------
def compute_added_mass(mesh, velocity=VELOCITY):
    """Solve exterior Dirichlet for translating cylinder and return A_11.

    Boundary condition: u = -U·x  (rigid-body translation along +x).
    Added mass A_11 = -ρ ∫ (∂φ/∂n_e) x ds  (per unit span), where ∂φ/∂n_e is the
    solved normal_derivative (fluid-domain normal, i.e. inward to the body),
    and x is the panel midpoint x-coordinate.
    
    This formula comes from the definition: A_ij = -ρ ∫_Γ φ_n x_j ds
    for translation along x_i.
    """
    # Dirichlet trace: u = -U * x at each panel midpoint
    x_coords = mesh.centers[:, 0]
    boundary_values = -velocity * x_coords

    # Solve exterior problem
    result = solve_laplace_exterior_dirichlet(
        mesh,
        boundary_values,
        reference_length=2.0,  # safe for a=1 circle
    )

    # Added mass: A_11 = -ρ ∫ q_e * x ds
    # q_e is the fluid-domain normal derivative (inward to body).
    lengths = mesh.lengths
    integral_qx = np.dot(result.normal_derivative * x_coords, lengths)
    added_mass = -DENSITY * integral_qx

    return added_mass, result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    results = []
    for n_panels in PANELS:
        mesh = regular_polygon(n_panels, radius=RADIUS)
        A_num, sol = compute_added_mass(mesh)
        rel_error = abs(A_num - A_EXACT) / A_EXACT
        results.append({
            "panels": n_panels,
            "added_mass": float(A_num),
            "exact": float(A_EXACT),
            "relative_error": float(rel_error),
            "condition_number": float(sol.condition_number),
            "residual_l2": float(sol.residual_l2),
        })
        print(f"  {n_panels:4d} panels: A = {A_num:.10f}, "
              f"rel_err = {rel_error:.6e}, cond = {sol.condition_number:.2e}")

    # Verdict
    all_pass = all(r["relative_error"] < 0.01 for r in results)
    verdict = {
        "case": "2D_translating_cylinder_added_mass",
        "exact_added_mass": A_EXACT,
        "criterion": "relative_error < 0.01",
        "results": results,
        "verdict": "PASS" if all_pass else "FAIL",
        "details": {
            "radius": RADIUS,
            "density": DENSITY,
            "velocity": VELOCITY,
            "panel_counts": PANELS,
        },
    }

    out_dir = Path(".")
    out_dir.mkdir(exist_ok=True)

    # Write verdict.json
    with open(out_dir / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"\nverdict.json written. Overall: {verdict['verdict']}")

    # Plot convergence
    panels_arr = np.array([r["panels"] for r in results])
    errors = np.array([r["relative_error"] for r in results])
    added_masses = np.array([r["added_mass"] for r in results])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: Added mass convergence
    ax1.plot(panels_arr, added_masses, "o-", label="BEM A_11", linewidth=2, markersize=8)
    ax1.axhline(A_EXACT, color="r", linestyle="--", label=f"Analytical ρπa² = {A_EXACT:.6f}")
    ax1.set_xlabel("Number of panels")
    ax1.set_ylabel("Added mass A_11")
    ax1.set_title("Added-mass convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 2: Relative error
    ax2.semilogy(panels_arr, errors, "s-", color="tab:orange", linewidth=2, markersize=8)
    ax2.axhline(0.01, color="r", linestyle="--", label="Criterion (1%)")
    ax2.set_xlabel("Number of panels")
    ax2.set_ylabel("Relative error")
    ax2.set_title("Convergence of relative error")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    print(f"convergence.png written.")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
