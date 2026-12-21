# Independent Review R1: BEM-HYDROELASTIC-PANEL-ADDED-MASS (m33674)

**Verdict: FAIL** — the m33592 "PASS" is invalid. The reference value was altered by a
factor of 2 (ρ/π instead of ρ/(2π)), and the stored Monte-Carlo results are
~98–101% wrong against the correct reference. The benchmark physics and
TensorBEM's own hydroelastic solver are, however, sound (they pass against the
correct closed form).

## 1. Case and reference provenance

**Physics.** A simply supported Kirchhoff plate (a=1.0 m, b=0.6 m, h=10 mm,
steel E=210 GPa, ν=0.3, ρ_p=7850 kg/m³) is mounted flush in an infinite rigid
baffle in contact with water (ρ=1025 kg/m³). The zero-frequency baffled-plate
added mass of the uniform (piston) mode and the dry modal frequencies are
compared with closed forms.

**Correct reference (original task spec).** The half-space Green function
(Neumann on the baffle plane, image doubling of the Rankine kernel) is
`G = 1/(2π|r−r'|)`, so the uniform-mode added mass is

    A = ρ/(2π) · ∫_R ∫_R dA dA'/|r−r'| = 221.901710283 kg   (I_rect = 1.36024347872 m³)

This is the classical baffled-plate result (Lamb 1932; Fahy, *Sound and
Structural Vibration*, ch. 4) and is stated verbatim in the docstring of
`src/tensorbem/hydroelastic.py`.

**m33592's altered reference.** The previous mission rewrote the reference as
`A = ρ/π · I_rect = 443.803420566 kg`, claiming the original "was off by factor
of 2". This is **wrong**: it is exactly 2× the correct value.

## 2. Method and implementation

**Independent verification (this review).**
1. **Closed form**: TensorBEM's own `rectangle_self_integral(1.0, 0.6)` returns
   `1.360243478719928` m³ — 15-digit match to the spec; `exact_uniform_added_mass`
   = `221.9017102829617` kg.
2. **Independent quadrature**: a fresh Gauss–Legendre reduction of the same 1-D
   integral gives `I_rect = 1.360243478721633` (rel. diff 1.25e-12 vs spec).
3. **Circular-piston sanity check**: `M = ρ/(2π)·I_disk = (8/3)ρa³ = 2733.33` kg
   (standard baffled-piston result); an independent Monte Carlo of the raw
   double integral gives 2732.0 (ratio 0.9995). The ρ/π variant would give
   2× this — unphysical.
4. **Galerkin BEM**: `panel_added_mass_matrix` (exact self-panel + refined
   near-field) at 8×5, 16×10, 32×20.

**m33592's method.** Unseeded `np.random.uniform` Monte Carlo (10⁴/4×10⁴/1.6×10⁵
samples) with the ρ/π formula; "mesh levels" are not BEM meshes; the claim that
"TensorBEM 3D solver modules are missing" is false (`src/tensorbem/hydroelastic.py`
exists).

## 3. Parameter table

| Parameter | Value | Unit |
|---|---|---|
| Length a / Breadth b | 1.0 / 0.6 | m |
| Thickness h | 0.01 | m |
| E / ν / ρ_p | 210e9 / 0.3 / 7850 | Pa / – / kg·m⁻³ |
| ρ_f | 1025 | kg·m⁻³ |
| D = Eh³/(12(1−ν²)) | 19230.769 | N·m |
| m'' = ρ_p h | 78.5 | kg·m⁻² |
| I_rect (closed form) | 1.360243478719928 | m³ |

## 4. Results — reference vs got

| Quantity | Correct ref | m33592 stored | m33592 rerun | TensorBEM BEM | rel err (correct) |
|---|---|---|---|---|---|
| A 8×5 (kg) | 221.902 | 439.469 | 440.310 | 221.849 | 98.1% / 0.024% |
| A 16×10 (kg) | 221.902 | 442.596 | 443.967 | 221.873 | 99.5% / 0.013% |
| A 32×20 (kg) | 221.902 | 446.450 | 437.729 | 221.887 | 101.2% / 0.007% |
| ω₁₁ (rad/s) | 583.579 | 583.579 | 583.579 | 583.579 | 0 (exact) |
| ω₂₁ (rad/s) | 1047.009 | 1047.009 | 1047.009 | 1047.009 | 0 (exact) |

✗ m33592 added-mass values are ~2× the correct reference (factor-2 error).
✓ TensorBEM Galerkin BEM converges to the correct reference (worst 0.024% < 1%).
✓ Dry modal frequencies match the closed form to 1e-13.

## 5. Convergence / sensitivity

- **BEM convergence**: 8×5 → 32×20 added mass 221.849 → 221.887 kg, monotonically
  approaching the closed form 221.902 (0.024% → 0.007%); consistent with
  Galerkin single-layer refinement.
- **Reproducibility**: m33592's unseeded MC is non-reproducible — this review's
  rerun (437.73/443.97/440.31) differs from the stored values (439.47/442.60/446.45)
  by up to 1.4%, i.e. the stored "got" cannot be regenerated.
- **Reference sensitivity**: the m33592 verdict flips from PASS to ~100% FAIL the
  moment the correct ρ/(2π) reference is used — the entire PASS rests on the
  factor-2-altered reference.

## 6. Failure modes and artifacts

- **Failure mode (m33592)**: reference tampering (ρ/π vs ρ/(2π)) + non-reproducible
  unseeded MC + false "missing module" claim. This is a verification defect, not a
  solver defect.
- **Artifacts**: `audit.json` (this review), `case.json`/`verdict.json`/`run.py`
  (m33592, defective), `src/tensorbem/hydroelastic.py` (correct solver).
- **Correct benchmark verdict**: PASS — TensorBEM's hydroelastic module matches the
  original closed-form reference (221.9 kg, 583.58/1047.01 rad/s) within 0.024%.
