#!/usr/bin/env python3
"""Generate figures for BEM-CONE-INDENTATION benchmark."""

import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path(__file__).resolve().parent / "results.json"
with open(results_path) as f:
    data = json.load(f)

results = data["results"]
P_ref = data["P_ref"]
a_ref = data["a_ref"]

# --- Figure 1: Load convergence ---
fig, ax = plt.subplots(figsize=(8, 6))
n_elements = [r["n_elements"] for r in results]
errors = [r["rel_error"] for r in results]
ax.loglog(n_elements, errors, 'o-', label='BEM QP')
ax.axhline(y=0.01, color='r', linestyle='--', label='1% tolerance')
ax.set_xlabel('Number of ring elements')
ax.set_ylabel('Relative error of P (%)')
ax.set_title('Load convergence: BEM vs Sneddon (1965)')
ax.legend()
ax.grid(True, which='both')
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "figures" / "convergence.png")
plt.close(fig)

# --- Figure 2: Pressure distribution (finest mesh) ---
fig, ax = plt.subplots(figsize=(8, 6))
finest = results[-1]
# Re-run to get pressure data
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tensorbem.boussinesq_halfspace import solve_cone_punch

res = solve_cone_punch(200e9, 0.3, 30.0, 1e-4, n_elements=finest["n_elements"])
r = res.pressure_r
p = res.pressure_got

# Sneddon pressure: p(r) = (E*/π) * ln((a+r)/(a-r)) * cot(α)
E_star = 200e9 / (1 - 0.3**2)
alpha_rad = math.radians(30.0)
cot_alpha = 1.0 / math.tan(alpha_rad)
p_sneddon = (E_star / math.pi) * np.log((a_ref + r) / (a_ref - r)) * cot_alpha

ax.plot(r * 1e6, p / 1e6, 'o-', label='BEM QP')
ax.plot(r * 1e6, p_sneddon / 1e6, '--', label='Sneddon (1965)')
ax.set_xlabel('Radius r (μm)')
ax.set_ylabel('Pressure p (MPa)')
ax.set_title('Pressure distribution: BEM vs Sneddon (1965)')
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "figures" / "pressure.png")
plt.close(fig)

print("Figures generated successfully.")
