# BEM-FLEXURAL-GRAVITY — flexural-gravity dispersion under an elastic ice sheet

**Case** `BEM-FLEXURAL-GRAVITY` · **mission** 30337 · **round** 1 · **verdict** **PASS**
**Repository** TensorBEM · **branch** agent/m30337

## 1. Problem and reference provenance

A Kirchhoff ice plate (thickness `h_ice = 0.5 m`, Young's modulus `E = 2e10 Pa`,
Poisson's ratio `nu = 0.3`, flexural rigidity `D = E h^3/(12(1-nu^2))`) floats on
water of depth `H = 100 m`.  The linearised **flexural-gravity dispersion**
(Fox & Squire 1990, Proc. R. Soc. London A 430:67–77; Squire, Khurshudov &
Kuchma 1995) is the closed form

    omega^2 = (g k + D k^5 / rho_w) tanh(k H),   D = E h^3 / (12 (1 - nu^2)).

The benchmark asks: **does the BEM free-surface Green's function with the ice
boundary condition reproduce this dispersion?**  It is graded at four
wavenumbers spanning the gravity-dominated (`k = 0.05`), mixed (`k = 0.1`),
flexural-dominated (`k = 0.5`) and strongly-flexural (`k = 1.0`) regimes.

**Reference check (independent re-derivation).**  `D = 2e10 * 0.5^3 / (12 * 0.91)
= 2.289377289e8 N·m`; the spec value `2.289377e8` is the 7-digit rounding
(1.3e-7 relative).  Evaluating the closed form at the four wavenumbers gives
`0.7483847 / 1.7928201 / 83.5745902 / 472.6136779 rad/s`, matching the spec
values (`0.748385 / 1.79282 / 83.57459 / 472.613678`) to 6+ significant digits.
**No correction needed** (the rounding is far below the 1% tolerance).

## 2. Method and implementation

Two independent numerical routes, both reusing existing TensorBEM capability
(no new solver code):

1. **BEM depth factor (primary "got").**  One period cell `0 <= x <= 2 pi/k`,
   `-H <= z <= 0` of the ice-covered basin is discretised with constant panels
   and the Laplace boundary integral equation is solved
   (`tensorbem.ice_mass_loading_dispersion.strip_bem_depth_factor`).  The
   free-surface trace `phi = cos(k x)` is prescribed, the flux `q = dphi/dn` is
   solved for, and the depth factor `Lambda = (dphi/dz)/phi` is read off as the
   L2 Rayleigh quotient.  The flexural-gravity Robin condition
   `(rho_w g + D k^4) dphi/dz = rho_w omega^2 phi` then gives
   `omega_bem^2 = (g + D k^4/rho_w) * Lambda_bem`.  **`tanh(k H)` never enters
   the numerical side** — the depth factor is the only place where the geometry
   enters, and it is produced by the BEM solve.

2. **Green's-function kernel (secondary).**  The 3-D finite-depth kernel
   (`tensorbem.finite_depth3d.green_function_3d` / `green_gradient_z_3d`)
   evaluated at `nu = K_fg = rho_w omega^2/(rho_w g + D k^4)` must satisfy the
   free-surface condition `dG/dz = K_fg G` on `z = 0`, and its propagating pole
   `k0` must solve `k0 tanh(k0 H) = K_fg`.

## 3. Parameter table

| quantity | symbol | value | unit |
|---|---|---|---|
| ice thickness | h_ice | 0.5 | m |
| Young's modulus | E | 2.0e10 | Pa |
| Poisson's ratio | nu | 0.3 | — |
| flexural rigidity | D | 2.289377289e8 | N·m |
| water depth | H | 100 | m |
| water density | rho_w | 1025 | kg/m^3 |
| gravity | g | 9.80665 | m/s^2 |
| wavenumbers | k | 0.05, 0.1, 0.5, 1.0 | rad/m |
| panels per wavelength | — | 128 (main), 16–128 (convergence) | — |
| tolerance | — | 1% (worst of 4) | — |

## 4. Comparison table (ref vs got)

| k (rad/m) | kH | omega_ref (rad/s) | omega_bem (rad/s) | rel error | pass |
|---|---|---|---|---|---|
| 0.05 | 5 | 0.74838475 | 0.74857258 | 2.51e-4 | ✓ |
| 0.10 | 10 | 1.79282007 | 1.79327539 | 2.54e-4 | ✓ |
| 0.50 | 50 | 83.57459024 | 83.59640115 | 2.61e-4 | ✓ |
| 1.00 | 100 | 472.61367790 | 472.73756082 | 2.62e-4 | ✓ |

**Worst rel error 2.62e-4 (0.026%) ≤ 1% tolerance → PASS.**

Green's-function kernel (secondary route):

| k | K_fg = k tanh(kH) | kernel pole k0 | pole rel error | \|dG/dz − K_fg G\|/\|dG/dz\| |
|---|---|---|---|---|---|
| 0.05 | 0.04999546 | 0.05000000 | 1.5e-14 | 2.2e-14 |
| 0.10 | 0.10000000 | 0.10000000 | 5.6e-15 | 6.1e-15 |
| 0.50 | 0.50000000 | 0.50000000 | 7.2e-15 | 1.6e-14 |
| 1.00 | 1.00000000 | 1.00000000 | 3.6e-15 | 1.5e-14 |

The kernel's free-surface residual is at machine precision (~1e-14) and its
pole reproduces the closed-form dispersion to ~1e-14 — the "BEM free-surface
Green's function with the ice boundary condition" is verified at the kernel
level as well as the depth-factor level.

## 5. Convergence and sensitivity

1. **Panel convergence (monotonic).**  For every wavenumber the omega relative
   error decreases monotonically with panels per wavelength:
   `6.4e-3 (16) → 2.1e-3 (32) → 7.1e-4 (64) → 2.5e-4 (128)`, the expected
   O(h^2) trend for constant panels (see `figures/convergence.png`).
2. **Regime uniformity.**  The error is essentially flat across the four
   regimes (2.5e-4 at k=0.05 to 2.6e-4 at k=1.0): the BEM depth factor is
   accurate in both the gravity-dominated (small k, where the flexural term is
   negligible) and the flexural-dominated (large k, where the gravity term is
   negligible) limits — no regime-specific degradation.
3. **D-rounding insensitivity.**  The spec D (2.289377e8) vs exact D
   (2.289377289e8) differ by 1.3e-7 relative, far below the 1% tolerance; the
   benchmark uses the exact D from the formula.

## 6. Failure modes and artifacts

- **No failure in this run.**  All four acceptance criteria pass
  (A1 worst rel error ≤ 1%, A2 monotonic convergence, A3 kernel free-surface
  residual < 1e-9, A4 kernel pole ≤ 1%).
- **Pre-existing test debt (not caused by this benchmark).**
  `tests/test_flexural_gravity_fox_squire.py` carries legacy Fox-Squire
  reference arrays (e.g. k=0.1 → omega=0.314) whose provenance the file itself
  flags as "not reproduced"; they are inconsistent with the actual dispersion
  (k=0.1 at E=5 GPa, h=1 m, H=200 m gives omega=2.357), so the wavenumber
  round-trip and group-velocity tests fail.  This is a separate
  reference-provenance issue, out of scope for the present benchmark (which
  uses the *programmatically evaluated* closed form, not a transcribed table).
- **Artifacts:** `benchmarks/BEM-FLEXURAL-GRAVITY/{case.json, run.py,
  results.json, verdict.json, make_figures.py, figures/*.png}`.
- **Reproduce:** `PYTHONPATH=src python3 benchmarks/BEM-FLEXURAL-GRAVITY/run.py
  --json benchmarks/BEM-FLEXURAL-GRAVITY/results.json` (~7 s wall, local;
  far below the 10-min cluster threshold).

## Ecosystem friction (honest)

- The benchmark reuses `strip_bem_depth_factor` (the mass-loading BEM) as the
  depth-factor engine; the flexural-gravity conversion
  `omega^2 = (g + D k^4/rho_w) * Lambda` is a 3-line algebraic map.  No new
  solver code was needed — the "BEM free-surface Green's function" capability
  already exists and is exercised here for the first time in the
  flexural-gravity (non-mass-loading) regime.
- The pre-existing Fox-Squire legacy-table inconsistency is a genuine
  reference-provenance debt in the repo (flagged in the test file itself);
  it does not affect this benchmark's verdict.
