#!/usr/bin/env python3
"""Generate far-field pressure comparison figure for BEM-2D-ACOUSTIC-CYL."""

import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = "benchmarks/BEM-2D-ACOUSTIC-CYL"
results = json.load(open(f"{HERE}/results.json"))

# Extract data
ladder = results["ladder"]
finest = ladder[-1]
angle_scan = results["angle_scan_finest"]

# Graded angles
graded_angles = [0.0, math.pi/2, math.pi]
graded_bem = finest["abs_ps_far"]
graded_ref = [results["reference"]["abs_ps_theta_0"],
              results["reference"]["abs_ps_theta_pi_over_2"],
              results["reference"]["abs_ps_theta_pi"]]

# Plot 1: Far-field pressure vs angle
fig, ax = plt.subplots(figsize=(8, 6))
angles_deg = [a * 180 / math.pi for a in [s["theta_rad"] for s in angle_scan]]
bem_vals = [s["abs_ps_bem"] for s in angle_scan]
ref_vals = [s["abs_ps_ref"] for s in angle_scan]

ax.plot(angles_deg, ref_vals, 'k--', label='Exact Hankel Series', linewidth=2)
ax.plot(angles_deg, bem_vals, 'b-o', label='BEM (1024 panels)', markersize=4)
ax.set_xlabel('Angle (degrees)')
ax.set_ylabel('|p_s| / p0')
ax.set_title('Far-field scattered pressure: BEM vs Exact Hankel Series')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{HERE}/fig_farfield.png", dpi=150)
plt.close()

# Plot 2: Convergence
fig, ax = plt.subplots(figsize=(8, 6))
panels = [l["panels"] for l in ladder]
worst_errors = [l["worst_rel_error"] for l in ladder]
ax.loglog(panels, worst_errors, 'ro-', label='Worst relative error')

# Fit convergence order
orders = results["convergence_order_last3"]
if len(orders) >= 1:
    # Plot reference slope
    h_ref = np.array([128, 256, 512, 1024])
    e_ref = worst_errors[-1] * (1024 / h_ref) ** orders[-1]
    ax.loglog(h_ref, e_ref, 'k--', label=f'Convergence order ~{orders[-1]:.2f}')

ax.set_xlabel('Number of panels')
ax.set_ylabel('Worst relative error')
ax.set_title('Convergence study: BEM-2D-ACOUSTIC-CYL')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{HERE}/fig_convergence.png", dpi=150)
plt.close()

print("Figures saved.")
