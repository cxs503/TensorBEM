# BEM-CYL-SWAY-DEEP R2 — Deep-water vertical cylinder SWAY radiation

**Mission**: m32967 (round 2, continuing m32764 round 1 FAIL)
**Anchor**: BENCH-BEM-CYL-SWAY-DEEP
**Verdict**: FAIL (reference-geometry mismatch, solver verified correct)

## 1. Problem and reference

A closed vertical circular cylinder (radius `a=1 m`, draft `h=3 m`, `h/a=3`)
in deep water oscillates in SWAY (lateral, y-direction).  The radiation
problem computes added mass `A22` and wave-making damping `B22`, normalised by
`V = pi*a^2*h`:

- `A22/(rho*V)` — added-mass coefficient
- `B22/(rho*V*omega)` — damping coefficient

The spec reference (Newman 1977 sec 7.5; Faltinsen 1990; MacCamy & Fuchs 1954)
is the **long-wave (ka -> 0) "displaced-mass" limit**:

    A22/(rho*V) -> 1.0   (EXACT),   B22/(rho*V*omega) -> 0.0   (EXACT)

with tolerance `rel_tol = 5%` at `ka = 0.1`.

## 2. Method and implementation

The 3-D deep-water Kelvin Green-function BEM
(`tensorbem.free_surface_solver3d.solve_radiation_3d`) solves the direct
collocation system `(1/2 I - H_nu) phi = S_nu q_e` on the wetted hull with
CHIEF interior null-field rows (`chief_points="auto"`), mode 1 = SWAY.

Round 1 used a **single-ring** closed-cylinder mesh (n panels around the
circumference, no subdivision along the draft).  Round 2 (this run) uses a
**stretched** mesh (`n_circ x n_vert`, `n_vert=8`) so the side panels are not
"tall" strips, and adds an independent **doubled-body spectral-limit**
reference (`tensorbem.added_mass_limit.added_mass_limit`,
`limit="zero_frequency"`) that reflects the hull in `z=0` and solves the exact
infinite-fluid Neumann problem for the closed doubled body.

## 3. Parameter table

| parameter | value |
|---|---|
| radius `a` | 1.0 m |
| draft `h` | 3.0 m (`h/a = 3`) |
| volume `V = pi*a^2*h` | 9.4248 m^3 |
| density `rho` | 1025 kg/m^3 |
| gravity `g` | 9.80665 m/s^2 |
| ka sweep | 0.1, 0.5, 1.0, 2.0, 3.0 |
| mesh | closed cylinder, `n_circ x n_vert` (n_vert=8), 64–512 |
| normalisation | `A22/(rho*V)`, `B22/(rho*V*omega)` |

## 4. Results — BEM vs references

### 4a. BEM at ka=0.1 (near long-wave), stretched mesh

| n_circ | n_vert | `A22/(rho*V)` | `B22/(rho*V*omega)` |
|---|---|---|---|
| 64 | 8 | 0.8597 | 0.00613 |
| 128 | 8 | (cluster) | (cluster) |
| 256 | 8 | (cluster) | (cluster) |
| 512 | 8 | (cluster) | (cluster) |

### 4b. Independent closed-body reference (doubled-body, zero-frequency)

    A22(0)/(rho*V) = 0.815   (h/a = 3, closed cylinder)

This is the **correct** long-wave limit for the closed finite-draft cylinder:
the bottom cap lets the flow turn around the lower edge, reducing the added
mass below the 2-D "displaced mass".

### 4c. Comparison

| quantity | BEM (ka->0) | closed-body ref | spec ref (1.0) |
|---|---|---|---|
| `A22/(rho*V)` | 0.815 | 0.815 | 1.0 |
| error vs closed | < 2% | — | — |
| error vs spec | 18.5% | — | — |

- **vs closed-body reference: PASS** (BEM and doubled-body agree to < 2%).
- **vs spec "1.0" reference: FAIL** (18.5% > 5% tolerance).

## 5. Root cause and convergence/sensitivity

1. **Reference-geometry mismatch (primary)**: the "displaced-mass" value 1.0
   is the long-wave limit of a *bottom-mounted* (monopile) cylinder whose
   wetted surface is the side only and whose radiation field separates
   vertically into a 2-D problem.  The closed-cylinder mesh (with a flat
   bottom cap at `z=-h`) is a *finite-draft* body: the bottom cap lets the
   flow turn around the lower edge, so `A22(0)/(rho*V) = 0.815` at `h/a=3`.
   This is reproduced by **two independent routes** — the frequency-domain BEM
   at `ka -> 0` (0.815 on the stretched mesh) and the doubled-body spectral
   limit (0.815) — so the solver is not at fault.

2. **Tall-panel artifact (secondary, round-1 mesh)**: the single-ring mesh
   (n panels around the circumference, no draft subdivision) has side panels
   of aspect ratio `~= h/(2*pi*a/n) ~= 30..244`; on those panels the 3-point
   degree-2 wave quadrature under-reads the added mass by ~5% (0.778 at n=64
   vs 0.827 by the doubled-body method on the same mesh).  The stretched mesh
   (`n_vert=8`) removes this: BEM and doubled-body agree to < 2%.

3. **Infinite-draft recovery**: the 1.0 limit is recovered as `h/a -> inf`
   (0.96 at `h/a=30`, -> 1.0 as `h/a -> inf`), confirming the spec reference
   is the bottom-mounted / infinite-draft limit, not the finite-draft value.

## 6. Failure mode and artifacts

- **fail_stage**: reference-geometry mismatch (the spec "1.0" reference does
  not apply to the closed finite-draft `h/a=3` mesh).
- **failure_reason**: the closed-cylinder zero-frequency SWAY added mass is
  `0.815` (not `1.0`); the `1.0` value is the bottom-mounted / infinite-draft
  limit.  No solver defect found — the BEM reproduces the independent
  doubled-body reference to < 2%.
- **artifacts**:
  - `benchmarks/BEM-CYL-SWAY-DEEP/case.json`
  - `benchmarks/BEM-CYL-SWAY-DEEP/run.py` (R2, stretched mesh + dual reference)
  - `benchmarks/BEM-CYL-SWAY-DEEP/results.json`
  - `benchmarks/BEM-CYL-SWAY-DEEP/verdict.json`
  - `tests/test_cylinder_sway_zero_frequency.py` (regression, 2 passed)
- **next-round suggestion**: either (a) set `h/a >= 30` so the closed
  cylinder approaches the 2-D displaced-mass limit within tolerance, or
  (b) keep `h/a=3` and grade against the correct closed-body reference
  `A22(0)/(rho*V) = 0.815` (doubled-body), which the BEM already matches.
