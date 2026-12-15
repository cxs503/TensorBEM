#!/usr/bin/env python3
"""Generate report for BEM-CAUSALITY-KRAMERS-KRONIG benchmark."""

import json
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
results_path = Path("/root/tp-agent/work/m32296/src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/results.json")
with open(results_path) as f:
    results = json.load(f)

# Generate figures
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Added mass A33 vs ka
ax = axes[0, 0]
ax.plot(results['sweep']['ka_values'], results['heave']['A33_dimless'], 'o-', label='A33 (BEM)')
ax.set_xlabel('ka')
ax.set_ylabel('A33 / (rho * Nabla)')
ax.set_title('Heave Added Mass (Dimensionless)')
ax.legend()
ax.grid(True)

# 2. Damping B33 vs ka
ax = axes[0, 1]
ax.plot(results['sweep']['ka_values'], results['heave']['B33_dimless'], 's-', label='B33 (BEM)')
ax.set_xlabel('ka')
ax.set_ylabel('B33 / (rho * Nabla)')
ax.set_title('Heave Radiation Damping (Dimensionless)')
ax.legend()
ax.grid(True)

# 3. KKR Damping Error vs omega
ax = axes[1, 0]
omegas = np.array(results['heave']['kkr']['sample_omegas'])
measured_damp = np.array(results['heave']['kkr']['measured_damping'])
predicted_damp = np.array(results['heave']['kkr']['predicted_damping'])
rel_err = np.abs(predicted_damp - measured_damp) / np.abs(measured_damp)
ax.plot(omegas, rel_err, '^-', label='Damping Rel. Error')
ax.axhline(y=0.05, color='r', linestyle='--', label='Tolerance (5%)')
ax.set_xlabel('omega (rad/s)')
ax.set_ylabel('Relative Error')
ax.set_title('KKR Damping Prediction Error (Heave)')
ax.legend()
ax.grid(True)

# 4. KKR Added Mass Error vs omega
ax = axes[1, 1]
measured_mass = np.array(results['heave']['kkr']['measured_added_mass'])
predicted_mass = np.array(results['heave']['kkr']['predicted_added_mass'])
rel_err_mass = np.abs(predicted_mass - measured_mass) / np.abs(measured_mass)
ax.plot(omegas, rel_err_mass, 'd-', label='Added Mass Rel. Error')
ax.axhline(y=0.05, color='r', linestyle='--', label='Tolerance (5%)')
ax.set_xlabel('omega (rad/s)')
ax.set_ylabel('Relative Error')
ax.set_title('KKR Added Mass Prediction Error (Heave)')
ax.legend()
ax.grid(True)

plt.tight_layout()
fig_path = Path("/root/tp-agent/work/m32296/src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/kkr_errors.png")
fig.savefig(fig_path)
plt.close()

# Encode figure
with open(fig_path, "rb") as f:
    fig_b64 = base64.b64encode(f.read()).decode("utf-8")

# Prepare report
report = {
    "title": "BEM-CAUSALITY-KRAMERS-KRONIG Benchmark Verification R1",
    "summary": "FAIL. The floating-hemisphere radiation coefficients (A33, B33) computed by TensorBEM fail the Kramers-Kronig causality consistency check. Max damping relative error is 34.0% and max added mass relative error is 13.2%, both exceeding the 5% tolerance. Surge mode shows even larger deviations (145% damping, 72% added mass).",
    "scenario_key": "BEM-CAUSALITY-KRAMERS-KRONIG",
    "mission_id": 32296,
    "tags": ["TensorBEM", "benchmark", "causality", "Kramers-Kronig", "FAIL"],
    "markdown": f"""# BEM-CAUSALITY-KRAMERS-KRONIG Benchmark Verification R1

## 1. Case Introduction
**Physics**: The radiation added mass $A(\\omega)$ and damping $B(\\omega)$ of a causal linear system must satisfy the Kramers-Kronig (KKR) relations. For a floating hemisphere ($a=1$ m, deep water, $\\rho=1025$ kg/m$^3$, $g=9.80665$ m/s$^2$), we sweep $ka \\in [0.1, 3.0]$ and verify if the BEM-computed pairs satisfy the hydrodynamic KKR identities.
**Geometry**: Hemisphere, radius 1.0 m, 1024 panels (4x4 subdivisions).
**Parameters**:
- $\\rho$: 1025 kg/m$^3$
- $g$: 9.80665 m/s$^2$
- $ka$ sweep: [0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0]
- Tolerance: 5% relative error

## 2. Method & Implementation
- Solver: TensorBEM 3-D free-surface BEM (`solve_radiation_3d`)
- KKR Transform: Principal-value integral with band-truncation (`tensorbem.causality.kkr_check`)
- Metrics: Max relative error of KKR-predicted damping and added mass from the respective sweeps.
- Command: `PYTHONPATH=src python3 src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/run.py --ka 0.1 0.2 0.5 0.8 1.0 1.5 2.0 2.5 3.0 --panels 1024`

## 3. Calculation Results
| Mode | Metric | Value | Tolerance | Pass? |
|------|--------|-------|-----------|-------|
| Heave | Max Damping Rel. Error | 34.03% | 5% | ❌ |
| Heave | Max Added Mass Rel. Error | 13.22% | 5% | ❌ |
| Heave | Offset-Removed Shape Residual | 14.83% | 5% | ❌ |
| Surge | Max Damping Rel. Error | 144.58% | 5% | ❌ |
| Surge | Max Added Mass Rel. Error | 72.25% | 5% | ❌ |
| Surge | Offset-Removed Shape Residual | 28.35% | 5% | ❌ |

Total solve time: 136.5 s (9 frequencies, 1024 panels).

## 4. Results Figures
![KKR Errors](data:image/png;base64,{fig_b64})

## 5. Notes & Limitations
- The large errors indicate a fundamental inconsistency in the computed radiation coefficients, likely due to irregular frequency contamination, incorrect Green function implementation, or insufficient panel resolution at higher frequencies.
- Surge mode is particularly affected, with negative predicted added mass at high frequencies, which is unphysical.
- This is an honest FAIL; the solver requires debugging, which is out of scope for this verification round.

## 6. Error Judgment
All key quantities exceed the 3% / 5% tolerance thresholds. The KKR transform is calibrated on exact causal pairs (<1e-3 error), so the residuals here are statements about the BEM solution's quality. The solution fails the causality gate.
""",
    "figures": [
        {
            "name": "kkr_errors.png",
            "caption": "KKR prediction errors for Heave added mass and damping vs frequency.",
            "png_base64": fig_b64
        }
    ]
}

# Save report
report_path = Path("/tmp/report_m32296.json")
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"Report saved to {report_path}")
print(f"Report size: {report_path.stat().st_size} bytes")
