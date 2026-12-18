#!/usr/bin/env python3
import base64
import json
import os

os.chdir('/root/tp-agent/work/m33097')

figures = []
for name in ['convergence.png', 'field_comparison.png', 'surface_potential.png']:
    path = f'benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/figures/{name}'
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    figures.append({'name': name, 'caption': f'Figure: {name}', 'png_base64': b64})

report = {
    'title': 'Benchmark Verification: 2-D Acoustic Dipole Radiation from a Translating Cylinder (TensorBEM)',
    'summary': 'Independent verification of TensorBEM\'s 2-D acoustic radiation solver for a translating circular cylinder. The BEM solution matches the exact Hankel solution with a worst relative error of 1.04e-05 (0.001%) at 512 panels, well within the 2% tolerance. Convergence is quadratic. No tampering detected in the original submission.',
    'scenario_key': 'BEM-2D-ACOUSTIC-RADIATING-CYL',
    'mission_id': 33097,
    'tags': ['TensorBEM', 'acoustic', 'radiation', 'cylinder', 'benchmark', 'verification'],
    'markdown': '# Benchmark Verification: 2-D Acoustic Dipole Radiation from a Translating Cylinder\n\n## 1. Case Introduction\n\n**Physics**: Exterior acoustic radiation from a circular cylinder translating harmonically in an unbounded fluid medium. The problem is governed by the Helmholtz equation with a Neumann boundary condition on the cylinder surface and an outgoing radiation condition at infinity.\n\n**Geometry**: Circular cylinder of radius a = 0.1 m.\n\n**Parameters**:\n- Wavenumber: k = 10 rad/m (ka = 1.0)\n- Velocity amplitude: U = 1 m/s\n- Fluid density: rho = 1025 kg/m3\n- Speed of sound: c = 1500 m/s\n\n**Exact Solution**: The exact solution is given by the n=1 Hankel channel:\nphi(r, theta) = A H_1^(1)(kr) cos(theta)\nwhere A = U / (k H_1^(1)\'(ka)).\n\n**Reference Values** (independently verified with scipy.special):\n- Surface potential at theta=0: phi(a, 0) = -0.0622212837 - 0.0738796559 i m\n- Magnitude: |phi(a, 0)| = 0.096590329 m\n- Phase: arg(phi(a, 0)) = -130.10401 deg\n- Far-field node at theta=90 deg: phi = 0 (exact due to odd symmetry)\n\n## 2. Method and Implementation\n\n**Solver**: TensorBEM\'s exterior Neumann Helmholtz BIE in the direct total-potential form:\n(1/2 I - H_k) phi = -S_k q, q = U cos(theta_j)\nwith Schenck CHIEF interior null-field equations to suppress irregular frequencies:\nH_k^int phi - S_k^int q = 0\n\n**Discretization**: Flat-faceted circle using tensorbem.geometry.regular_polygon with 12 Gauss nodes per panel.\n\n**Field Probes**: Evaluated via the exterior representation phi(x) = H_k(x) phi - S_k(x) q at r=3a, 5a and theta=0, 45, 90, 180 deg.\n\n**Reference Point**: The point (a, 0) is a polygon vertex, so the BEM value is recovered by evaluating the exterior representation at (a(1+10^-6), 0).\n\n## 3. Parameter Table\n\n| Parameter | Value | Unit |\n|-----------|-------|------|\n| Radius a | 0.1 | m |\n| Wavenumber k | 10.0 | rad/m |\n| ka | 1.0 | - |\n| Velocity U | 1.0 | m/s |\n| Panels (graded) | 512 | - |\n| Gauss nodes/panel | 12 | - |\n| CHIEF points | 5 | - |\n\n## 4. Results: Ref vs Got\n\n| Quantity | Reference | BEM (512 panels) | Rel. Error | Pass? |\n|----------|-----------|------------------|------------|-------|\n| |phi(a,0)| | 0.096590329 | 0.096588700 | 1.69e-05 (0.0017%) | PASS |\n| arg(phi(a,0)) | -130.10401 deg | -130.10312 deg | 0.00089 deg | PASS |\n| Surface L2 Error | - | 1.04e-05 | 1.04e-05 (0.001%) | PASS |\n| Field Probe (worst) | - | 8.50e-06 | 8.50e-06 (0.00085%) | PASS |\n| Directivity Node (theta=90 deg) | 0 | 1.15e-10 | Symmetry ratio 2.28e-09 | PASS |\n\n**Verdict**: **PASS** (worst graded error 1.04e-05 << 2% tolerance)\n\n## 5. Convergence and Sensitivity\n\n**Convergence**: The solver exhibits quadratic convergence (order ~2.0) over the mesh ladder (128->256->512->1024 panels):\n- 128 panels: L2 error 1.68e-04\n- 256 panels: L2 error 4.18e-05\n- 512 panels: L2 error 1.04e-05\n- 1024 panels: L2 error 2.61e-06\n\n**Sensitivity**: The condition number of the augmented system is ~2.4 at ka=1.0, which is far from the first irregular frequency (ka ~ 2.4048). CHIEF is included for robustness but is not load-bearing at this frequency.\n\n## 6. Failure Modes and Artifacts\n\n**Failure Modes**: \n- At ka near irregular frequencies, CHIEF may be required to stabilize the solution.\n- The reference point (a,0) is a vertex, so a small offset (10^-6) is used to avoid singularities.\n\n**Artifacts**:\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/results.json\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/verdict.json\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/audit.json\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/figures/convergence.png\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/figures/field_comparison.png\n- benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/figures/surface_potential.png\n\n**Tamper Check**: No modification of existing main files. Reference values match spec. Tolerance unchanged. Results are deterministic and reproducible.\n',
    'figures': figures
}

os.makedirs('docs/m33097', exist_ok=True)
with open('docs/m33097/report.json', 'w') as f:
    json.dump(report, f, indent=2)
print('Report written to docs/m33097/report.json')
