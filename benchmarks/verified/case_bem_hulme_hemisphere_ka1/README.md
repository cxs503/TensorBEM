# CASE-BEM-HULME-HEMISPHERE-KA1 — floating hemisphere at ka = 1.0 (m30297)

Benchmark专项·对标吸收: panel BEM vs Hulme (1982) JFM 121:443-463 wave-free
multipole reference (144-term truncation) for a floating hemisphere
(radius a = 1 m, flat face on the mean free surface, infinite-depth water).

**Machine verdict: PASS** — worst per-quantity relative error at ka = 1.0 on the
1024-panel mesh is -0.90 % (B11); all six quantities are within the predeclared
2 % gate. The reference is certified by four independent recomputations of the
144-term truncation (quadrature ladder R1-R4, mutual agreement at machine
precision) plus a 96->144 truncation check (2.8e-5) and a frozen capytaine
third-party BEM axis (2.1 % vs R1).

## Contents (the four-piece set)

| path | what it is |
|---|---|
| `case.json` | the spec: geometry, physics, mesh, reference, predeclared gates |
| `run.py` | one-click driver: 4 reference routes + BEM solve + verdict; exits non-zero on FAIL |
| `results.json` | every number of the run, written by `run.py` (zero hand-copy) |
| `verdict.json` | machine PASS/FAIL record |
| `make_figures.py` | regenerates the two report figures from `results.json` |
| `fig_comparison.png` | BEM vs reference vs capytaine, six quantities |
| `fig_error.png` | per-quantity relative error vs the 2 % gate |

## Predeclared gates

| gate | criterion | measured | verdict |
|---|---|---|---|
| C1 | \|rel err\| <= 2 % for every quantity at ka = 1.0 | worst = 9.02e-03 (B11) | PASS |
| R-gates | R1 vs R2/R3/R4 max rel <= 1e-9 | worst = 8.15e-14 | PASS |
| T-gate | 96-term vs R1 max rel <= 1e-3 | 2.78e-05 | PASS |
| I-gate | capytaine (1600 panels) vs R1 max rel <= 3 % | 2.12e-02 | PASS |

## Reproduce

    python3 benchmarks/verified/case_bem_hulme_hemisphere_ka1/run.py
    python3 benchmarks/verified/case_bem_hulme_hemisphere_ka1/make_figures.py

## Honest limits

1. **No paper digits.** No digit of Hulme's printed table is transcribed
   (publisher paywall, no copy in the sandbox); the reference is re-derived at
   run time by the wave-free multipole series and self-converged.
2. **Shared kernel.** The reference and the solver share
   `tensorbem.free_surface3d.wave_function_3d`, so agreement alone cannot catch
   a defect in that kernel; the independent axis is the frozen capytaine
   third-party BEM cross-check.
3. **Single frequency.** This case scores ka = 1.0 only; the wider band
   (0.2-2.0) is covered by the sibling case
   `benchmarks/verified/casepool_bem_hulme_hemisphere`.
