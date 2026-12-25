#!/usr/bin/env python3
"""Generate figures for BEM-CRACK-SIF-CONV benchmark report."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = WORKTREE_ROOT / "benchmarks" / "BEM-CRACK-SIF-CONV" / "results.json"
FIGURES_DIR = WORKTREE_ROOT / "benchmarks" / "BEM-CRACK-SIF-CONV" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load results
with open(RESULTS_PATH) as f:
    data = json.load(f)

K_ref = data["K_ref_MPa"]
results = data["results"]
n_list = [r["n_elements"] for r in results]
K_got_list = [r["K_I_got_MPa"] for r in results]
err_list = [r["rel_error"] * 100 for r in results]  # percentage
cond_list = [r["condition_number"] for r in results]

# --- Figure 1: K_I convergence ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.plot(n_list, K_got_list, 'bo-', label='BEM Chebyshev DD', linewidth=2, markersize=8)
ax.axhline(y=K_ref, color='r', linestyle='--', linewidth=2, label=f'Tada reference ({K_ref:.6f})')
ax.axhline(y=K_ref * 1.02, color='g', linestyle=':', linewidth=1, alpha=0.7, label='+2% tolerance')
ax.axhline(y=K_ref * 0.98, color='g', linestyle=':', linewidth=1, alpha=0.7, label='-2% tolerance')
ax.set_xlabel('Number of elements', fontsize=12)
ax.set_ylabel(r'$K_I$ (MPa$\sqrt{\mathrm{m}}$)', fontsize=12)
ax.set_title('Centre Crack Mode-I SIF Convergence\n(Chebyshev DD Collocation)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
ax.set_yscale('log')
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig01_KI_convergence.png", dpi=80)
plt.close(fig)
print(f"Saved {FIGURES_DIR / 'fig01_KI_convergence.png'}")

# --- Figure 2: Relative error vs n ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.semilogx(n_list, err_list, 'bo-', linewidth=2, markersize=8)
ax.axhline(y=2.0, color='r', linestyle='--', linewidth=2, label='2% tolerance')
ax.axhline(y=0.0, color='g', linestyle='-', linewidth=1, alpha=0.5)
ax.set_xlabel('Number of elements', fontsize=12)
ax.set_ylabel('Relative error (%)', fontsize=12)
ax.set_title('Centre Crack SIF Relative Error\n(Chebyshev DD, exact for uniform loading)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig02_relative_error.png", dpi=80)
plt.close(fig)
print(f"Saved {FIGURES_DIR / 'fig02_relative_error.png'}")

# --- Figure 3: Condition number vs n ---
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.semilogx(n_list, cond_list, 'bo-', linewidth=2, markersize=8)
ax.set_xlabel('Number of elements', fontsize=12)
ax.set_ylabel('Condition number', fontsize=12)
ax.set_title('Chebyshev DD Matrix Condition Number\n(centre crack, uniform loading)', fontsize=13)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig03_condition_number.png", dpi=80)
plt.close(fig)
print(f"Saved {FIGURES_DIR / 'fig03_condition_number.png'}")

# --- Figure 4: COD profile (analytical) ---
from tensorbem.crack_sif import analytical_cod
SIGMA = 100e6
A = 0.01
E = 200e9
NU = 0.3
E_PRIME = E / (1 - NU**2)

x = np.linspace(-A * 0.999, A * 0.999, 200)
cod = analytical_cod(x, SIGMA, A, E_PRIME)

fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.plot(x * 1000, cod * 1e6, 'b-', linewidth=2, label='Analytical COD')
ax.axvline(x=0, color='k', linestyle='--', alpha=0.3, label='Crack centre')
ax.set_xlabel('Position x (mm)', fontsize=12)
ax.set_ylabel(r'COD $D_y$ ($\mu$m)', fontsize=12)
ax.set_title('Crack-Opening Displacement Profile\n(Centre crack, plane strain)', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig04_COD_profile.png", dpi=80)
plt.close(fig)
print(f"Saved {FIGURES_DIR / 'fig04_COD_profile.png'}")

# --- Figure 5: SIF comparison table ---
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.axis('off')

table_data = []
for r in results:
    table_data.append([
        str(r["n_elements"]),
        f"{r['K_I_got_MPa']:.6f}",
        f"{r['K_I_ref_MPa']:.6f}",
        f"{r['rel_error']*100:.6f}%",
        "PASS" if r["pass"] else "FAIL"
    ])

table = ax.table(
    cellText=table_data,
    colLabels=['n', 'K_I (MPa√m)', 'K_I ref', 'rel_error', 'verdict'],
    loc='center',
    cellLoc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)

# Color the verdict column
for i in range(len(table_data)):
    verdict_cell = table[(i+1, 4)]
    if table_data[i][4] == 'PASS':
        verdict_cell.set_facecolor('#90EE90')
    else:
        verdict_cell.set_facecolor('#FFB6C6')

# Color the header
for i in range(5):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax.set_title('BEM-CRACK-SIF-CONV: Convergence Study Results', fontsize=14, pad=20)
fig.savefig(FIGURES_DIR / "fig05_results_table.png", dpi=80, bbox_inches='tight')
plt.close(fig)
print(f"Saved {FIGURES_DIR / 'fig05_results_table.png'}")

print("\nAll figures generated successfully.")
