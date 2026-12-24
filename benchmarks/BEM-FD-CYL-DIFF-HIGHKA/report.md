# Independent Verification: Finite-Depth Cylinder Diffraction (BEM-FD-CYL-DIFF-HIGHKA)

## 1. Case Introduction

**Physics:** 2-D regular-wave diffraction by a submerged circular cylinder in constant-depth water at higher wavenumber than the existing ka=0.6 case.

**Geometry:**
- Cylinder radius: a = 1.0 m
- Submergence (axis depth): f = 2.0 m
- Water depth: h = 4.0 m
- Wave amplitude: A = 1.0 m
- Fluid density: rho = 1025.0 kg/m³
- Gravity: g = 9.80665 m/s²

**Parameters:**
| Parameter | Value |
|-----------|-------|
| ka (wavenumber-radius product) | 1.0, 1.5 |
| Mesh | 256 flat panels (circle) |
| Gauss nodes per panel | 8 |
| MFS sources | 32 (at 0.55a radius) |

**Three Correctness Channels:**
1. **BEM vs MFS force:** |F_bem - F_mfs| / |F_mfs| <= 0.02
2. **Haskind reciprocity:** |Fz_bem - Fz_haskind| / |Fz_haskind| <= 0.02
3. **Energy balance:** |R|² + |T|² - 1 < 1e-6

## 2. Methodology

**BEM Solver:** Indirect single-layer finite-depth boundary element method.
- Kernel: Finite-depth Green function with propagating mode
- Discretisation: Piecewise constant source density on 256 flat panels
- Quadrature: 8-point Gauss per panel for smooth kernel factors
- Far-field: Per-panel Gauss quadrature for R/T coefficient extraction (restores machine-precision energy balance)

**MFS Reference:** Method of fundamental solutions (independent discretisation).
- 32 point sources on circle at 0.55a radius inside body
- Collocation at panel centres, least-squares fit
- Shares no matrix entries with BEM panel method

**Haskind Reciprocity:** Exciting force from radiation solve alone.
- X_j = -i*omega*rho * integral(phi_I*n_j - phi_j*d(phi_I)/dn) ds
- Uses no diffraction solve - independent verification channel

**Verification Process:**
1. Independent rerun: `python3 benchmarks/BEM-FD-CYL-DIFF-HIGHKA/run.py --ka 1.0 1.5 --panels 256 --json results.json`
2. All references computed at runtime (zero hand-copy)
3. Cross-check runtime MFS/Haskind values against design-time spec values

## 3. Computational Results

### ka = 1.0 (omega = 3.1316 rad/s, k0 = 1.0007 1/m)

| Quantity | BEM | MFS Reference | Rel Error | Pass? |
|----------|-----|---------------|-----------|-------|
| |Fx| (N) | 7257.9182 | 7245.4252 | 0.189% | YES (<2%) |
| |Fz| (N) | 7654.9851 | 7638.3316 | 0.233% | YES (<2%) |
| |Fz| Haskind (N) | 7654.9851 | 7654.9657 | 0.00032% | YES (<2%) |
| Energy balance | - | - | 6.7e-16 | YES (<1e-6) |

### ka = 1.5 (omega = 3.8354 rad/s, k0 = 1.5000 1/m)

| Quantity | BEM | MFS Reference | Rel Error | Pass? |
|----------|-----|---------------|-----------|-------|
| |Fx| (N) | 3816.8574 | 3810.8141 | 0.163% | YES (<2%) |
| |Fz| (N) | 4085.8138 | 4077.6504 | 0.204% | YES (<2%) |
| |Fz| Haskind (N) | 4085.8138 | 4085.7875 | 0.00068% | YES (<2%) |
| Energy balance | - | - | 0.0 | YES (<1e-6) |

### Design-Time Cross-Check

| Quantity | Design Spec | Runtime Value | Rel Diff |
|----------|-------------|---------------|----------|
| |Fx| ka=1.0 MFS | 7244.01 | 7245.4252 | 0.020% |
| |Fz| ka=1.0 MFS | 7636.65 | 7638.3316 | 0.022% |
| |Fz| ka=1.0 Haskind | 7669.93 | 7654.9657 | 0.195% |
| |Fx| ka=1.5 MFS | 3810.23 | 3810.8141 | 0.015% |
| |Fz| ka=1.5 MFS | 4077.03 | 4077.6504 | 0.015% |

Note: Haskind design-time value (7669.93) differs from runtime (7654.97) by 0.20% because Haskind force depends on the radiation solve mesh; the design-time probe used a different mesh. Runtime values are authoritative.

## 4. Figures

See attached figures:
- fig1_field_ka1.0.png: Free-surface elevation field
- fig2_forces.png: Force comparison + energy balance
- fig3_convergence.png: Mesh convergence study

## 5. Notes and Limitations

**Strengths:**
- Three independent correctness channels all pass
- Energy balance at machine precision (Gauss quadrature working correctly)
- Haskind reciprocity holds to discretisation accuracy (<7e-6)
- MFS reference uses completely different discretisation (point sources vs panels)

**Limitations:**
- Only 256 panels tested (convergence ladder shows ~O(1/N) convergence)
- No cross-validation against external BEM codes (Capytaine, WAMIT)
- Deep-water limit (h->infinity) not checked for consistency with free_surface_solver
- MFS kernel condition number ~2.2e4 (ill-conditioned but well-posed)

**Applicability:**
- Valid for submerged circular cylinders in constant-depth water
- ka up to 1.5 tested; higher ka may need finer mesh
- 2-D strip theory (infinite span)

## 6. Error Assessment

| Channel | Worst Error | Tolerance | <3%? |
|---------|-------------|-----------|------|
| Force BEM vs MFS (ka=1.0 Fz) | 0.233% | 2.0% | **YES** |
| Force BEM vs MFS (ka=1.5 Fz) | 0.204% | 2.0% | **YES** |
| Haskind reciprocity (ka=1.5) | 0.00068% | 2.0% | **YES** |
| Energy balance (ka=1.0) | 6.7e-16 | 1e-6 | **YES** |

**Overall verdict: PASS** - All channels well within tolerance. Worst force error 0.23% is an order of magnitude below the 2% threshold.

## 7. Tamper Check

- git diff main...HEAD: Only new files added (case.json, run.py, results.json, verdict.json, figures, convergence_data.json)
- No modifications to existing reference values, tolerance thresholds, or test logic
- DESIGN_REF in run.py matches case.json spec values exactly
- All got values computed at runtime from BEM/MFS/Haskind solves (no hard-coding)
- Independent rerun produces identical results (all rel_error values match to machine precision)
