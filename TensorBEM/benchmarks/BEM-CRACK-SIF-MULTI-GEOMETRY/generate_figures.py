#!/usr/bin/env python3
"""Generate figures for BEM-CRACK-SIF-MULTI-GEOMETRY benchmark."""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Load results
results_path = Path(__file__).parent / "results.json"
with open(results_path) as f:
    data = json.load(f)

geometries = data["geometries"]
mesh_levels = data["mesh_levels"]

# --- Figure 1: K_I vs Mesh Level ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = {'centre': 'blue', 'edge': 'red', 'slant': 'green'}
markers = {'centre': 'o', 'edge': 's', 'slant': '^'}

for idx, (geo_name, geo_data) in enumerate(geometries.items()):
    ax = axes[idx]
    n_elems = [r["n_elements"] for r in geo_data["results"]]
    k_got = [r["K_I_got"] for r in geo_data["results"]]
    k_ref = geo_data["K_ref"]
    
    ax.plot(n_elems, k_got, marker=markers[geo_name], color=colors[geo_name], label='BEM (constant-DD)', linewidth=2, markersize=8)
    ax.axhline(y=k_ref, color=colors[geo_name], linestyle='--', alpha=0.5, label=f'Tada (ref={k_ref/1e6:.2f} MPa√m)')
    
    ax.set_xlabel('Number of Elements', fontsize=12)
    ax.set_ylabel('K_I (Pa√m)', fontsize=12)
    ax.set_title(f'{geo_name.capitalize()} Crack', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

plt.tight_layout()
fig.savefig(Path(__file__).parent / "figures" / "ki_vs_mesh.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("Saved ki_vs_mesh.png")

# --- Figure 2: Relative Error vs Mesh Level ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (geo_name, geo_data) in enumerate(geometries.items()):
    ax = axes[idx]
    n_elems = [r["n_elements"] for r in geo_data["results"]]
    errors = [r["rel_error"] * 100 for r in geo_data["results"]]
    
    ax.plot(n_elems, errors, marker=markers[geo_name], color=colors[geo_name], linewidth=2, markersize=8)
    ax.axhline(y=5.0, color='gray', linestyle=':', alpha=0.5, label='5% tolerance')
    
    ax.set_xlabel('Number of Elements', fontsize=12)
    ax.set_ylabel('Relative Error (%)', fontsize=12)
    ax.set_title(f'{geo_name.capitalize()} Crack - Error', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

plt.tight_layout()
fig.savefig(Path(__file__).parent / "figures" / "error_vs_mesh.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("Saved error_vs_mesh.png")

# --- Figure 3: Convergence Rate (Log-Log) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (geo_name, geo_data) in enumerate(geometries.items()):
    ax = axes[idx]
    n_elems = [r["n_elements"] for r in geo_data["results"]]
    errors = [r["rel_error"] for r in geo_data["results"]]
    h_vals = [1.0 / n for n in n_elems]
    
    ax.loglog(h_vals, errors, marker=markers[geo_name], color=colors[geo_name], linewidth=2, markersize=8, label='BEM error')
    
    # Plot reference convergence lines
    h_ref = np.array(h_vals)
    ax.loglog(h_ref, errors[0] * (h_ref / h_vals[0]) ** 1.0, 'k--', alpha=0.3, label='O(h)')
    ax.loglog(h_ref, errors[0] * (h_ref / h_vals[0]) ** 0.5, 'k:', alpha=0.3, label='O(h^0.5)')
    
    conv_rate = geo_data["convergence_rate"]
    ax.set_xlabel('1/n (element size)', fontsize=12)
    ax.set_ylabel('Relative Error', fontsize=12)
    ax.set_title(f'{geo_name.capitalize()} Crack - Convergence\nRate: {conv_rate:.4f}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(Path(__file__).parent / "figures" / "convergence.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("Saved convergence.png")

print("All figures generated.")
