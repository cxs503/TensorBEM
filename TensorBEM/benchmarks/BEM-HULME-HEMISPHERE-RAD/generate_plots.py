#!/usr/bin/env python3
"""Generate comparison plots for BEM-HULME-HEMISPHERE-RAD."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[3]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.analytic import hulme_hemisphere_radiation

def generate_plots(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load results
    results_path = out_dir / "results.json"
    with open(results_path) as f:
        results = json.load(f)
    
    ka_values = [r["ka"] for r in results]
    A33_bem = [r["A33_dimless"] for r in results]
    A33_ref = [r["ref_A33"] for r in results]
    A11_bem = [r["A11_dimless"] for r in results]
    A11_ref = [r["ref_A11"] for r in results]
    
    # Generate fine ka range for reference curve
    ka_fine = np.linspace(0.01, 0.25, 100)
    A33_ref_fine = []
    A11_ref_fine = []
    for ka in ka_fine:
        ref = hulme_hemisphere_radiation(ka, n_terms=48, quad_order=128)
        A33_ref_fine.append(ref.heave_added_mass_dimless)
        A11_ref_fine.append(ref.surge_added_mass_dimless)
    
    # Plot 1: A33 comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(ka_fine, A33_ref_fine, 'b-', label='Hulme (1982) reference', linewidth=2)
    ax.plot(ka_values, A33_bem, 'ro', label='BEM (256 panels)', markersize=8)
    ax.set_xlabel('ka', fontsize=12)
    ax.set_ylabel('A33 / (ρ∇)', fontsize=12)
    ax.set_title('Heave Added Mass: BEM vs Hulme (1982)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "A33_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved A33_comparison.png")
    
    # Plot 2: A11 comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(ka_fine, A11_ref_fine, 'b-', label='Hulme (1982) reference', linewidth=2)
    ax.plot(ka_values, A11_bem, 'ro', label='BEM (256 panels)', markersize=8)
    ax.set_xlabel('ka', fontsize=12)
    ax.set_ylabel('A11 / (ρ∇)', fontsize=12)
    ax.set_title('Surge Added Mass: BEM vs Hulme (1982)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "A11_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved A11_comparison.png")
    
    # Plot 3: Error vs ka
    fig, ax = plt.subplots(figsize=(8, 6))
    err_A33 = [abs(A33_bem[i] - A33_ref[i]) / abs(A33_ref[i]) for i in range(len(ka_values))]
    ax.plot(ka_values, err_A33, 'go-', label='A33 relative error', linewidth=2, markersize=8)
    ax.axhline(y=0.15, color='r', linestyle='--', label='15% tolerance', linewidth=1)
    ax.set_xlabel('ka', fontsize=12)
    ax.set_ylabel('Relative error', fontsize=12)
    ax.set_title('Heave Added Mass Error vs ka', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "error_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved error_comparison.png")

if __name__ == "__main__":
    out_dir = Path("TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD")
    generate_plots(out_dir)
