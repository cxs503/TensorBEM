# BEM-HULME-HEMISPHERE-RAD — T1 full-band validation (mission 31560)

Full `ka ∈ [0.05, 2.0]` validation of the TensorBEM 3-D deep-water Kelvin
Green-function BEM against the Hulme (1982) floating-hemisphere radiation
reference, for the added mass A11 (surge) and A33 (heave).

## Verdict

**PASS** — worst relative error over the full 40-point band is **0.5256 %**
(A33 @ ka = 2.0), below the predeclared 3 % gate. All 40 ka points pass; no
out-of-gate ka. The reference values are recomputed by four independent routes
(max pairwise spread 6.3e-06, below the 0.5 % self-consistency gate).

## Files

| file | role |
|---|---|
| `ka_range_validation.json` | **primary artefact**: 40 per-ka rows (BEM + 4-route reference + errors + spreads), the predeclared gates G1/G2/G3, environment, mesh, normalisation, reference provenance |
| `case.json` | predeclared experiment design (decision, alternatives, metrics, thresholds, stopping rule, controls) |
| `results/ka_*.json` | 40 raw per-ka rows (one file per ka, the zero-hand-copy source) |
| `reference_routes.py` | the four independent reference routes (R1..R4) |
| `run_ka_range.py` | driver: `--shard i --shards 40` (one ka per shard) / `--merge` |
| `make_figures.py` | report figures from `ka_range_validation.json` |
| `make_report.py` | paper-level report (all numbers injected from the artefact) |
| `report.md` | the published report (also POSTed to /tensor/reports, id 30985) |
| `figures/*.png` | coefficient / error / four-route-spread curves |

## The four reference routes

- **R1** in-repo `tensorbem.analytic.hulme_hemisphere_radiation`, 144 terms, 288-pt Gauss-Legendre (primary reference).
- **R2** in-repo, 288 terms, 576-pt GL (truncation convergence).
- **R3** independent implementation of the same Hulme Galerkin projection: `scipy.special.lpmv` Legendre, `scipy.special.jv` wave-function imaginary part, independent 256-pt GL projection quadrature, independently assembled + solved system. The real wave integral `F(X,Y)` and its first derivatives come from the shared audited kernel `tensorbem.free_surface3d.wave_function_3d` (documented; R3's independence is at the Legendre / quadrature / solve level).
- **R4** R3 coefficients + explicit surface-integral evaluation of the added mass on an independent 512-pt GL grid.

## Reproduce

```
# single ka (local smoke)
PYTHONPATH=src python3 benchmarks/bem-hulme-hemisphere-rad/run_ka_range.py --ka 0.5 --out <dir>

# full band (cluster, one shard per ka, then merge)
for i in $(seq 0 39); do
  PYTHONPATH=src python3 benchmarks/bem-hulme-hemisphere-rad/run_ka_range.py \
      --shard $i --shards 40 --out results &
done; wait
PYTHONPATH=src python3 benchmarks/bem-hulme-hemisphere-rad/run_ka_range.py --merge --out results
```

Cluster job for this run: **cj10395** (40-way parallel + merge, rc=0).

## External anchor

Hulme, M.L. (1982). "The wave forces acting on a floating hemisphere undergoing
forced periodic oscillations." *J. Fluid Mech.* 121:443-463 — wave-free
spherical multipole expansion (the comparison core).
