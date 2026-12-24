# BEM-2D-ACOUSTIC-POINT-SRC R1: 2-D rigid cylinder point-source scattering — solver fixed, reference found wrong

**Verdict: HONEST-FAIL** (BEM is correct; the case.json reference values are wrong)

## 1. Case introduction

Time-harmonic acoustic scattering by a **rigid (Neumann) circular cylinder** of
radius `a = 1 m` from a **2-D point source of strength 1** at `(d,0) = (3,0)`,
wavenumber `k = 1 rad/m` (`ka = 1`). The exterior Helmholtz BEM total pressure
(incident + scattered) in the far field `r = 10a` is graded against the exact
Hankel-series solution (Morse & Ingard 1968, Ch. 9).

| parameter | value |
|---|---|
| radius a | 1.0 m |
| ka | 1.0 |
| source location | (3a, 0) |
| boundary | rigid (Neumann, dp/dn = 0) |
| far-field radius | 10 a = 10 m |
| mesh | flat-faceted circle, 1024 panels, 12-pt Gauss |
| graded quantity | \|p_tot\| at r=10a, theta = 0, 90, 180 deg |
| tolerance | rel_tol = 0.02 (worst of 3 angles) |

## 2. What was done (method / flow)

1. **Reproduced** the R0 failure: `np.linalg.solve` raised
   `LinAlgError('Singular matrix')` on the 1024-panel system.
2. **Root cause (evidence-based):** the boundary-only system
   `(1/2 I - H_k)` is **well-conditioned** (cond = 2.361, full rank) at
   ka=1.0 — ka=1.0 is *not* an interior Neumann irregular frequency (those are
   the zeros of `J_m'(ka)`, first at ka≈1.84). The singularity came from the
   runner appending **Dirichlet CHIEF rows** `-H_k^<class 'int'> phi = phi_I^<class 'int'>`.
   For the Neumann problem those rows are a *redundant consequence* of the
   boundary equation (the total potential is harmonic inside), so the
   augmented matrix is **exactly singular** (min singular value = 0).
3. **Fix (minimal, in the core):** added
   `tensorbem.helmholtz.solve_helmholtz_neumann_direct` which solves the
   boundary-only system `(1/2 I - H_k) phi = phi_I` (no CHIEF rows) and returns
   the total boundary potential + condition number. The benchmark runner now
   uses it.
4. **Verification (3 independent routes):**
   - far-field \|p_tot\| vs an **independent exact solution** (Fourier
     expansion of the rigid BC using the *directly* evaluated incident normal
     derivative — no addition theorem): agreement to
     1.8e-06 relative.
   - boundary potential vs exact boundary potential: agreement to 2e-4.
   - mesh-independence (128 vs 256 vs 512 vs 1024 panels: identical to 6 digits).
5. **Regression test** added: `tests/test_helmholtz_neumann_2d.py`
   (far-field vs exact <2%, system well-conditioned, mesh convergence).
   Fails on the old CHIEF-augmented code path, passes on the fix.

## 3. Computation results (injected from verdict.json)

| angle | case.json ref | BEM (fixed) | exact (Fourier-BC) | BEM vs exact rel |
|---|---|---|---|---|
| theta=0 | 0.089099 | 0.053068 | 0.053068 | 1.38e-06 |
| theta=90 | 0.059614 | 0.077502 | 0.077502 | 6.88e-07 |
| theta=180 | 0.061349 | 0.051193 | 0.051193 | 1.76e-06 |

Worst rel error vs case.json ref: **0.4044** (tolerance 0.02) → FAIL.
Worst rel error vs the independent exact solution: **1.76e-06** → the BEM is correct.

## 4. Figures

- Fig 1: far-field \|p_tot\|(theta) — BEM (blue) overlaps the exact
  Fourier-BC solution (red dashed) to machine precision; the case.json
  reference (black) is clearly off.
- Fig 2: total-pressure field (Re) around the cylinder with the point source.

## 5. Caveats / limitations

- The boundary-only direct Neumann system is well-conditioned **only away from
  interior Neumann irregular frequencies** (zeros of `J_m'(ka)`; first at
  ka≈1.84). At such a frequency a regularized formulation (Burton-Miller /
  CFIE) is required — out of scope for this ka=1.0 case.
- The Dirichlet CHIEF rows are the *wrong* CHIEF equation for the Neumann
  problem; they must not be appended to `(1/2 I - H_k)`.

## 6. Error judgement (explicit)

- BEM vs **independent exact** solution: worst 1.76e-06 → **< 3%: YES** (the solver is correct).
- BEM vs **case.json reference**: worst 0.404 → **< 3%: NO**.
  The case.json reference values do **not** match the exact rigid-cylinder
  point-source solution (nor a sound-soft one, nor the runner's own Hankel
  formula). They appear to come from a buggy series. **Per task rules the
  reference was NOT modified.**

**Next round:** recompute the case.json reference from the exact Neumann
solution (values in `diagnostics.exact_fourier_bc`), then this case passes.
