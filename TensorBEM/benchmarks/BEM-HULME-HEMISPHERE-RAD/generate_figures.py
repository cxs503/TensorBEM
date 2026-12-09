#!/usr/bin/env python3
"""Generate benchmark figures for BEM-HULME-HEMISPHERE-RAD."""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path("TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD/results.json")
with open(results_path) as f:
    results = json.load(f)

# Extract data
kas = [r['ka'] for r in results]
a33_got = [r['A33_dimless'] for r in results]
a33_ref = [r['ref_A33'] for r in results]
a11_got = [r['A11_dimless'] for r in results]
a11_ref = [r['ref_A11'] for r in results]

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# A33 plot
axes[0].plot(kas, a33_ref, 'o-', label='Hulme (1982) Ref', color='blue')
axes[0].plot(kas, a33_got, 's--', label='TensorBEM Got', color='red')
axes[0].set_xlabel('ka')
axes[0].set_ylabel('A33/(ρ∇)')
axes[0].set_title('Heave Added Mass')
axes[0].legend()
axes[0].grid(True)

# A11 plot
axes[1].plot(kas, a11_ref, 'o-', label='Hulme (1982) Ref', color='blue')
axes[1].plot(kas, a11_got, 's--', label='TensorBEM Got', color='red')
axes[1].set_xlabel('ka')
axes[1].set_ylabel('A11/(ρ∇)')
axes[1].set_title('Surge Added Mass')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
fig_path = Path("TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD/benchmark_comparison.png")
fig.savefig(fig_path, dpi=150)
plt.close(fig)

print(f"Figure saved to {fig_path}")
