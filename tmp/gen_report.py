import json
import base64

with open('/root/tp-agent/work/m33676/benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/figures/comparison.png', 'rb') as f:
    png_b64 = base64.b64encode(f.read()).decode('utf-8')

report = {
    'title': 'BEM-TANK-FREE-SURFACE-CORRECTION Benchmark Audit Report',
    'summary': 'Independent verification of the BEM-TANK-FREE-SURFACE-CORRECTION benchmark. The TensorBEM tank_free_surface module correctly implements the slack-tank correction with 0.0 relative error against standard formulas (Biran & Pulido 2014; IMO IS Code 2008).',
    'scenario_key': 'BEM-TANK-FREE-SURFACE-CORRECTION',
    'mission_id': 33676,
    'tags': ['benchmark', 'audit', 'BEM', 'tank-free-surface'],
    'markdown': '# BEM-TANK-FREE-SURFACE-CORRECTION Benchmark Audit Report\n\n## 1. Case Introduction\n**Physics**: Slack-tank free-surface correction to the roll/pitch hydrostatic restoring matrix and metacentric heights for a rectangular tank.\n**Geometry**: Ship hull of displaced volume 1800 m³ (L=50 m, B=12 m, T=3 m, Cb=1.0 rectangular barge) carrying one partially filled rectangular tank (10 m x 6 m free surface).\n**Parameters**:\n- Liquid density ($\\rho_l$): 1000 kg/m³\n- Water density ($\\rho_w$): 1025 kg/m³\n- Gravity ($g$): 9.80665 m/s²\n- Tank dimensions: Length $l=10$ m, Breadth $b=6$ m\n- Ship displacement ($\\nabla$): 1800 m³\n\n## 2. Method\nThe benchmark uses the `tensorbem.tank_free_surface` module from the TensorBEM repository.\n- **Primary Route**: Exact Green\'s-theorem polygon moments (`TankFreeSurface.from_polygon`).\n- **Cross-checks**: Closed-form rectangle constructor, centroid translation invariance, Gauss-Legendre quadrature of the liquid PE Hessian.\n- **Graded Quantities**:\n  - $dGM_T = \\rho_l \\cdot I_{xx} / (\\rho_w \\cdot \\nabla)$\n  - $dGM_L = \\rho_l \\cdot I_{yy} / (\\rho_w \\cdot \\nabla)$\n  - $dC44 = -\\rho_l \\cdot g \\cdot I_{xx}$\n  - $dC55 = -\\rho_l \\cdot g \\cdot I_{yy}$\n  with $I_{xx} = l \\cdot b^3 / 12 = 180$ m⁴, $I_{yy} = b \\cdot l^3 / 12 = 500$ m⁴.\n\n## 3. Parameters Table\n| Parameter | Value | Unit |\n|-----------|-------|------|\n| Tank Length | 10.0 | m |\n| Tank Breadth | 6.0 | m |\n| Ship Volume | 1800.0 | m³ |\n| Liquid Density | 1000.0 | kg/m³ |\n| Water Density | 1025.0 | kg/m³ |\n| Gravity | 9.80665 | m/s² |\n\n## 4. Results Comparison\n| Quantity | Reference (Spec) | Computed (Got) | Rel. Error | Pass? |\n|----------|------------------|----------------|------------|-------|\n| $dGM_T$ | 0.0975609756097561 | 0.0975609756097561 | 0.0 | ✅ |\n| $dGM_L$ | 0.27100271002710025 | 0.27100271002710025 | 0.0 | ✅ |\n| $dC44$ | -1765197.0 | -1765197.0 | 0.0 | ✅ |\n| $dC55$ | -4903325.0 | -4903325.0 | 0.0 | ✅ |\n\n**Worst Relative Error**: 0.0 (Tolerance: 1e-06)\n\n## 5. Convergence & Sensitivity\n- **Polygon vs Closed-form**: The exact polygon moments match the closed-form rectangle moments to machine precision.\n- **Translation Invariance**: The centroidal moments are invariant under translation of the polygon centroid.\n- **Quadrature Check**: Gauss-Legendre quadrature of the liquid PE Hessian matches the analytical $dC44$ and $dC55$ values.\n- **Application Check**: Applying the correction to a box-barge intact restoring matrix reduces $C44$ and $C55$ by exactly the correction values.\n\n## 6. Failure Modes & Artifacts\n- **Failure Modes**: None found. The implementation is exact for the rectangular tank geometry.\n- **Artifacts**:\n  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/case.json`\n  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/run.py`\n  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/results.json`\n  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/verdict.json`\n  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/audit.json`\n\n## 7. Audit Conclusion\nThe benchmark `BEM-TANK-FREE-SURFACE-CORRECTION` passes with 0.0 relative error. The reference values are derived from standard formulas (Biran & Pulido 2014; IMO IS Code 2008) and are confirmed by independent calculation. No tampering detected. The TensorBEM `tank_free_surface` module correctly implements the slack-tank correction.',
    'figures': [
        {
            'name': 'comparison.png',
            'caption': 'Comparison of reference and computed values for dGM_T, dGM_L, dC44, dC55',
            'png_base64': png_b64
        }
    ]
}

with open('/root/tp-agent/work/m33676/tmp/report.json', 'w') as f:
    json.dump(report, f)
