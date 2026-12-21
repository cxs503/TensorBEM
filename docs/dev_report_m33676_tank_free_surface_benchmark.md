# BEM-TANK-FREE-SURFACE-CORRECTION Benchmark Audit Report

## 1. Case Introduction
**Physics**: Slack-tank free-surface correction to the roll/pitch hydrostatic restoring matrix and metacentric heights for a rectangular tank.
**Geometry**: Ship hull of displaced volume 1800 m³ (L=50 m, B=12 m, T=3 m, Cb=1.0 rectangular barge) carrying one partially filled rectangular tank (10 m x 6 m free surface).
**Parameters**:
- Liquid density ($\rho_l$): 1000 kg/m³
- Water density ($\rho_w$): 1025 kg/m³
- Gravity ($g$): 9.80665 m/s²
- Tank dimensions: Length $l=10$ m, Breadth $b=6$ m
- Ship displacement ($\nabla$): 1800 m³

## 2. Method
The benchmark uses the `tensorbem.tank_free_surface` module from the TensorBEM repository.
- **Primary Route**: Exact Green's-theorem polygon moments (`TankFreeSurface.from_polygon`).
- **Cross-checks**: Closed-form rectangle constructor, centroid translation invariance, Gauss-Legendre quadrature of the liquid PE Hessian.
- **Graded Quantities**:
  - $dGM_T = \rho_l \cdot I_{xx} / (\rho_w \cdot \nabla)$
  - $dGM_L = \rho_l \cdot I_{yy} / (\rho_w \cdot \nabla)$
  - $dC44 = -\rho_l \cdot g \cdot I_{xx}$
  - $dC55 = -\rho_l \cdot g \cdot I_{yy}$
  with $I_{xx} = l \cdot b^3 / 12 = 180$ m⁴, $I_{yy} = b \cdot l^3 / 12 = 500$ m⁴.

## 3. Parameters Table
| Parameter | Value | Unit |
|-----------|-------|------|
| Tank Length | 10.0 | m |
| Tank Breadth | 6.0 | m |
| Ship Volume | 1800.0 | m³ |
| Liquid Density | 1000.0 | kg/m³ |
| Water Density | 1025.0 | kg/m³ |
| Gravity | 9.80665 | m/s² |

## 4. Results Comparison
| Quantity | Reference (Spec) | Computed (Got) | Rel. Error | Pass? |
|----------|------------------|----------------|------------|-------|
| $dGM_T$ | 0.0975609756097561 | 0.0975609756097561 | 0.0 | ✅ |
| $dGM_L$ | 0.27100271002710025 | 0.27100271002710025 | 0.0 | ✅ |
| $dC44$ | -1765197.0 | -1765197.0 | 0.0 | ✅ |
| $dC55$ | -4903325.0 | -4903325.0 | 0.0 | ✅ |

**Worst Relative Error**: 0.0 (Tolerance: 1e-06)

## 5. Convergence & Sensitivity
- **Polygon vs Closed-form**: The exact polygon moments match the closed-form rectangle moments to machine precision.
- **Translation Invariance**: The centroidal moments are invariant under translation of the polygon centroid.
- **Quadrature Check**: Gauss-Legendre quadrature of the liquid PE Hessian matches the analytical $dC44$ and $dC55$ values.
- **Application Check**: Applying the correction to a box-barge intact restoring matrix reduces $C44$ and $C55$ by exactly the correction values.

## 6. Failure Modes & Artifacts
- **Failure Modes**: None found. The implementation is exact for the rectangular tank geometry.
- **Artifacts**:
  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/case.json`
  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/run.py`
  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/results.json`
  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/verdict.json`
  - `benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/audit.json`

## 7. Audit Conclusion
The benchmark `BEM-TANK-FREE-SURFACE-CORRECTION` passes with 0.0 relative error. The reference values are derived from standard formulas (Biran & Pulido 2014; IMO IS Code 2008) and are confirmed by independent calculation. No tampering detected. The TensorBEM `tank_free_surface` module correctly implements the slack-tank correction.
