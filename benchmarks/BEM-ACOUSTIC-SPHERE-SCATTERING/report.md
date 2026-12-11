# BEM-ACOUSTIC-SPHERE-SCATTERING Benchmark Audit Report

## 1. Case Introduction
**Case**: Pulsating sphere acoustic scattering: pressure field vs exact Mie series solution.
**Physics**: Rigid sphere (radius $a=0.1$ m) in an unbounded fluid ($\rho=1025$ kg/m³, $c=1500$ m/s) subjected to a monochromatic incident plane acoustic wave ($\omega=100$ rad/s, $ka=0.667$). The scattered pressure field $p_{scat}(r, \theta)$ is compared against the exact Mie series solution.
**Reference**: Morse & Ingard, *Theoretical Acoustics*, McGraw-Hill, 1968, §8.4; Tranter, C. J., *Integral Transforms in Mathematical Physics*, Methuen, 1953, p. 243.
**Tolerance**: Relative error $\le 5\%$ for both pressure field and total scattering cross-section.

## 2. Methodology
**BEM Side**: TensorBEM Helmholtz exterior Neumann solve (`tensorbem.acoustic3d.solve_rigid_scattering`) on an icosphere mesh (subdivisions=3, 1280 panels). Scattered potential evaluated at observation points using `field_potential`. Total scattering cross-section computed via far-field pattern integral (`scattering_cross_section`).
**Reference Side**: Exact Mie series for a rigid sphere, evaluated independently using `scipy.special` (spherical_jn/spherical_yn), 20 terms.
**Normalisation**: $|p_{scat}|/(\rho c U_0)$ with unit incident potential amplitude ($U_0 = k$).
**Verification**: Independent Mie series calculation confirms reference values to $<10^{-15}$ absolute difference. Re-run of `run.py` produces identical results.

## 3. Parameters
| Parameter | Value |
|---|---|
| $ka$ | 0.667 |
| Mesh | Icosphere, subdivisions=3 (1280 panels) |
| Observation Radii | 0.2, 0.5, 1.0 m |
| Observation Angles | 0°, 45°, 90°, 135°, 180° |
| Mie Terms | 20 |

## 4. Results
| Quantity | Reference | BEM Got | Rel. Error | Pass? |
|---|---|---|---|---|
| $|p_{scat}|/(\rho c U_0)$ (worst) | $1.4765 \times 10^{-6}$ | $1.4638 \times 10^{-6}$ | 0.86% | ✅ |
| $\sigma_{scat}$ (m²) | $4.8264 \times 10^{-11}$ | $4.7485 \times 10^{-11}$ | 1.61% | ✅ |

**Worst Case**: $r=1.0$ m, $\theta=0^\circ$.
**Verdict**: PASS (both pressure and sigma errors well within 5% tolerance).

## 5. Convergence & Sensitivity
- **Mesh Resolution**: 1280 panels (closest valid icosphere count $\ge 640$). Errors are small (<2%), indicating adequate resolution for $ka=0.667$.
- **Mie Terms**: 20 terms sufficient for convergence at $ka=0.667$.

## 6. Friction & Limitations
- **Spec Locator**: `rigid_sphere_scattered_potential` is broken for all input shapes (scalar-only `_sphere_hankel`).
- **Suggested Command**: References non-existent module `tensorbem.benchmarks.acoustic3d_pulse_case`.
- **Mesh Count**: Spec asks for 640 panels, but icosphere counts are $20 \times 4^s$. Used 1280 panels.
- **Ecosystem Friction**: `rigid_sphere_scattered_potential` has no test coverage.

## 7. Audit Conclusion
The benchmark case `BEM-ACOUSTIC-SPHERE-SCATTERING` is **PASS**. The BEM solution matches the exact Mie series solution within the specified tolerance. No tampering detected. Independent verification confirms reference values.
