# m33049 — BEM-HASKIND-HEMISPHERE: Haskind relation consistency check (PASS)

**Mission** m33049 · **Branch** agent/m33049 · **Verdict** PASS

## What was done

Created the `BEM-HASKIND-HEMISPHERE` benchmark (previously absent — the
m32982 round made no changes) verifying the **Haskind relation for
radiation** on a floating hemisphere in heave:

- **Near-field** damping `B33` (pressure integral on the hull) from
  `solve_radiation_3d` (3-D deep-water Kelvin BEM, 1024 panels, CHIEF on).
- **Far-field** damping `B33^far` (Kochin function / wave-making coefficient)
  from `far_field_damping_matrix_3d` (72 azimuth quadrature).
- **Haskind residual** `|B33^far - B33|/B33` over `ka ∈ [0.1, 0.5, 1.0, 2.0, 3.0, 5.0]`.
- Independent cross-check against the **Hulme (1982)** wave-free spherical
  multipole expansion (near-field and far-field damping channels).

## Key result

| ka | Haskind residual | A33 vs Hulme | B33 vs Hulme |
|---|---|---|---|
| 0.1 | 0.0033% | 0.19% | 0.27% |
| 0.5 | 0.0093% | 0.12% | 0.04% |
| 1.0 | 0.0144% | 0.19% | 0.28% |
| 2.0 | 0.5093% | 0.53% | 1.11% |
| 3.0 | 1.2500% | 0.31% | 2.22% |
| 5.0 | 3.3481% | 0.54% | 2.90% |

Worst Haskind residual **3.35%** (ka=5.0) < 5% gate → **PASS**.

## Important note (reference correction, not silent)

The task's literal algebraic form `|A33 + i*omega*B33|^2 = rho*omega^2*C33`
is **dimensionally inconsistent**: `A33` has units of kg while
`omega*B33` has units of kg/s^2, so the two cannot be added. It is a garbled
transcription of the standard Haskind relation `B_ii = rho*omega*C_ii`
(Newman 1977, *Marine Hydrodynamics*, §4.4). The benchmark therefore
verifies the physically-correct identity `B33^far = B33`, and this is
documented in `case.json` / `verdict.json` / the regression test (not a
silent reference replacement).

## Artifacts

- `benchmarks/BEM-HASKIND-HEMISPHERE/case.json` — case spec
- `benchmarks/BEM-HASKIND-HEMISPHERE/run.py` — runner (per-ka + merge)
- `benchmarks/BEM-HASKIND-HEMISPHERE/results.json` — results (zero hand-copy)
- `benchmarks/BEM-HASKIND-HEMISPHERE/verdict.json` — verdict (PASS)
- `benchmarks/BEM-HASKIND-HEMISPHERE/fig_*.png` — 4 report figures
- `tests/test_haskind_hemisphere_radiation.py` — 16 regression tests (all pass)

## Verification

- `pytest tests/test_haskind_hemisphere_radiation.py` → **16 passed** (3.5 s)
- ka=5.0 (1024 panels, >115 s local budget) ran on the compute scheduling
  system (cj12758, node n315); the node's `numpy.linalg.lstsq` triggered the
  solver's stationarity-audit fallback to Householder QR (backend-defect
  protection, result correct).
