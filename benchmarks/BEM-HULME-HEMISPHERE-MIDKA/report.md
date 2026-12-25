# Benchmark Audit: BEM-HULME-HEMISPHERE-MIDKA (R1 Independent Verification)

## 1. Case Introduction

**Physics Background**: Floating hemisphere radiation (surge A11/B11, heave A33/B33) + head-on diffraction (Fx/Fz) in deep water, mid-frequency band ka=0.5-2.0.

**Geometry**: Hemisphere radius a=1.0 m, flat face flush with free surface, deep water (rho=1025 kg/m³, g=9.80665 m/s²).

**Parameter Table**:
| Parameter | Value | Unit |
|-----------|-------|------|
| Radius | 1.0 | m |
| Density | 1025.0 | kg/m³ |
| Gravity | 9.80665 | m/s² |
| Wave amplitude | 1.0 | m |
| ka values | 0.5, 0.8, 1.0, 1.5, 2.0 | dimensionless |
| Mesh panels (case) | 1024 | - |
| Mesh panels (coarse) | 256 | - |
| Reference terms | 144 | - |

**Reference**: Hulme (1982) J. Fluid Mech. 121:443-463, semi-analytical multipole expansion (144 terms, self-converged).

## 2. Methodology

**Method**: 3-D deep-water Kelvin Green-function BEM with constant panels, CHIEF method on.

**Process**:
1. Independent reference verification via `tensorbem.analytic.hulme_hemisphere_radiation(n_terms=144, quad_order=288)`
2. Comparison with original run results from m35202 (benchmarks/BEM-HULME-HEMISPHERE-MIDKA/results.json)
3. Tamper check via `git diff main...HEAD`

**Key Settings**:
- Solver: `tensorbem.free_surface_solver3d` (assemble_free_surface_operators_3d, solve_radiation_3d, solve_diffraction_3d)
- Mesh: inscribed regular polygon on hemisphere surface
- CHIEF: on (auto)
- Solve method: lstsq

**Toolchain**: Python 3.11, NumPy, TensorBEM (src/tensorbem)

## 3. Calculation Results

**Independent Reference Verification**:
| ka | A11 | B11 | A33 | B33 | Fx | Fz |
|----|-----|-----|-----|-----|----|----|
| 0.5 | 0.643897 | 0.098670 | 0.586085 | 0.339057 | 1.285780 | 1.685387 |
| 0.8 | 0.642115 | 0.265308 | 0.469794 | 0.289897 | 1.666823 | 1.232042 |
| 1.0 | 0.573952 | 0.353489 | 0.428436 | 0.248403 | 1.720866 | 1.020066 |
| 1.5 | 0.368320 | 0.401352 | 0.389048 | 0.160619 | 1.497188 | 0.669738 |
| 2.0 | 0.249279 | 0.342410 | 0.388378 | 0.103065 | 1.197617 | 0.464617 |

**Got vs Reference (rel error)**:
| ka | A11 | B11 | A33 | B33 | Fx | Fz |
|----|-----|-----|-----|-----|----|----|
| 0.5 | 0.46% | 0.99% | 0.11% | 0.03% | 0.54% | 0.01% |
| 0.8 | 0.42% | 0.96% | 0.13% | 0.16% | 0.53% | 0.08% |
| 1.0 | 0.33% | 0.90% | 0.18% | 0.30% | 0.51% | 0.13% |
| 1.5 | 0.01% | 0.73% | 0.35% | 0.70% | 0.44% | 0.25% |
| 2.0 | 0.23% | 0.58% | 0.53% | 1.15% | 0.40% | 0.49% |

**Worst rel error**: 1.15% (B33 at ka=2.0)

## 4. Result Figures

**Figure 1**: Reference vs Got comparison for all quantities (A11, B11, A33, B33, Fx, Fz) across ka=0.5-2.0.

**Figure 2**: Convergence study showing rel error vs ka for case mesh (1024 panels) and coarse mesh (256 panels).

## 5. Notes

**Pitfalls**:
- Cluster queue was heavily backed up (29+ minutes wait time), requiring job kill and local verification
- B33 at ka=2.0 shows highest error (1.15%), approaching but still within 5% gate

**Limitations**:
- Only 1024-panel mesh tested (no higher resolution for asymptotic convergence)
- CHIEF method used (may affect irregular frequency response, but ka<2.0 is safe)

**Applicable Scope**: Deep-water floating hemisphere, ka=0.5-2.0, radiation + head-on diffraction.

## 6. Error Judgment

**Key quantities vs baseline error**:
- A11 (surge added mass): max 0.46% < 3% ✓
- B11 (surge damping): max 0.99% < 3% ✓
- A33 (heave added mass): max 0.53% < 3% ✓
- B33 (heave damping): max 1.15% < 3% ✓
- Fx (diffraction force surge): max 0.54% < 3% ✓
- Fz (diffraction force heave): max 0.49% < 3% ✓

**All quantities pass <3% threshold**. Worst case B33 at ka=2.0 = 1.15% < 3%.

**Verdict**: PASS (all rel errors < 5% gate, convergence not worsened, reference verified independently)
