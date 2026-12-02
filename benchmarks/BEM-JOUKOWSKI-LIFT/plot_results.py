#!/usr/bin/env python3
"""Plotting script for BEM-JOUKOWSKI-LIFT benchmark."""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Add the TensorBEM source to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "TensorBEM" / "TensorBEM" / "src"))

from tensorbem.lifting import JoukowskiAirfoil, solve_lifting_flow

# Parameters
THICKNESS = 0.1
RADIUS = 1.0
ANGLES = [2.0, 4.0, 6.0]
PANEL_COUNTS = [32, 64, 128, 256]
SPEED = 1.0

def main():
    output_dir = Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Data for plots
    alpha_data = []
    error_data = []
    for alpha in ANGLES:
        foil = JoukowskiAirfoil(thickness=THICKNESS, transform_radius=RADIUS, alpha_deg=alpha)
        exact_cl = foil.exact_lift_coefficient(SPEED)
        for panels in PANEL_COUNTS:
            result = solve_lifting_flow(foil, panels, vortex_fraction=0.25)
            bem_cl = result.lift_coefficient_from_circulation
            rel_error = abs(bem_cl - exact_cl) / abs(exact_cl) if exact_cl != 0 else abs(bem_cl)
            alpha_data.append(alpha)
            error_data.append(rel_error)
    
    # Plot 1: Convergence
    fig, ax = plt.subplots(figsize=(8, 6))
    for alpha in ANGLES:
        mask = np.array(alpha_data) == alpha
        alphas = np.array(alpha_data)[mask]
        errors = np.array(error_data)[mask]
        ax.semilogy(PANEL_COUNTS, errors, 'o-', label=f'$\\alpha={alpha:.0f}^\\circ$')
    ax.axhline(0.02, color='r', linestyle='--', label='2% tolerance')
    ax.set_xlabel('Number of Panels')
    ax.set_ylabel('Relative Error in $C_L$')
    ax.set_title('Convergence of Lift Coefficient vs Panels')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "convergence.png", dpi=150)
    plt.close(fig)
    
    # Plot 2: Lift vs Alpha
    fig, ax = plt.subplots(figsize=(8, 6))
    for panels in PANEL_COUNTS:
        cl_values = []
        for alpha in ANGLES:
            foil = JoukowskiAirfoil(thickness=THICKNESS, transform_radius=RADIUS, alpha_deg=alpha)
            result = solve_lifting_flow(foil, panels, vortex_fraction=0.25)
            cl_values.append(result.lift_coefficient_from_circulation)
        ax.plot(ANGLES, cl_values, 'o-', label=f'{panels} panels')
    
    # Exact line
    exact_als = np.linspace(0, 8, 100)
    exact_cls = [JoukowskiAirfoil(THICKNESS, RADIUS, a).exact_lift_coefficient(SPEED) for a in exact_als]
    ax.plot(exact_als, exact_cls, 'k-', label='Exact (Kutta-Joukowski)')
    
    ax.set_xlabel('Angle of Attack $\\alpha$ [deg]')
    ax.set_ylabel('Lift Coefficient $C_L$')
    ax.set_title('Lift Coefficient vs Angle of Attack')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "lift_vs_alpha.png", dpi=150)
    plt.close(fig)
    
    print("Plots saved to", output_dir)

if __name__ == "__main__":
    main()
