# BEM-TWO-SPHERE-CAPACITANCE

**Two equal conducting spheres at common and opposite potentials: capacitance vs exact bispherical series**

Benchmark code: `BEM-TWO-SPHERE-CAPACITANCE` · Domain: exterior Laplace BEM (electrostatics) · Status: **PASS** (verified)

## Problem

Two equal conducting spheres of radius `a = 1 m`, centre separation `d = 3a`, in an unbounded
uniform medium of conductivity `sigma = 3.5 S/m`. The exterior Laplace BEM
(`tensorbem.panel_quadratic`, quadratic panels, all-Dirichlet) must recover the total current for

| mode | potentials | graded quantity |
|------|-----------|----------------|
| common | `V1 = V2 = +1 V` | pair capacitance `C_pair/eps0 = 2*(C11+C12)` |
| differential | `V1 = +1 V, V2 = -1 V` | charge magnitude `Q1/eps0 = C11 - C12` on the +1 V sphere |

The exact reference is the **bispherical-coordinate capacitance series** for two equal spheres
(Maxwell, *A Treatise on Electricity and Magnetism*, 1873; Smythe, *Static and Dynamic Electricity*,
3rd ed., 1968):

```
C11/eps0 = 4*pi*a*sinh(alpha) * sum_{n>=1} 1/sinh((2n-1)*alpha)
C12/eps0 = -4*pi*a*sinh(alpha) * sum_{n>=1} 1/sinh(2n*alpha)
cosh(alpha) = d/(2a)
```

The reference values are **recomputed in-run** from the series (n=100 terms, tail < 1e-30),
so the runner is self-verifying against the analytic construction (no hard-coded reference).

## Parameters

| parameter | value |
|-----------|-------|
| radius `a` | 1.0 m |
| centre separation `d` | 3.0 m (`d/a = 3.0`) |
| bispherical `alpha = acosh(d/(2a))` | 0.9624236501192069 |
| conductivity `sigma` | 3.5 S/m |
| potentials (common / differential) | `[1,1] V` / `[1,-1] V` |
| mesh | two icospheres, subdivisions 2/3/4 → 320/1280/5120 panels per sphere, merged as disconnected closed surfaces |
| quadrature | 8th-order isoparametric (areas), 16th-order self-interaction |
| tolerance | `rel_tol = 0.02` (2%) |

## Reference values (exact bispherical series)

| quantity | value | unit | source / locator |
|----------|-------|------|------------------|
| `C11/eps0` | 14.404672826018 | m (C/eps0) | `4*pi*a*sinh(alpha)*sum_odd` (Maxwell 1873; Smythe 1968) |
| `C12/eps0` | -4.889362018376 | m (C/eps0) | `-4*pi*a*sinh(alpha)*sum_even` (same series) |
| `C_pair/eps0 = 2*(C11+C12)` | 19.030621615284705 | m (C/eps0) | common-mode pair capacitance, both spheres at V=1 V |
| `Q1_diff/eps0 = C11-C12` | 19.294034844393586 | m (C/eps0) | differential-mode charge on the +1 V sphere |
| interference ratio `C_pair/(2*C_isolated)` | 0.7572043750460077 | dimensionless | `19.030621615285/(8*pi)`; between touching limit `ln(2)=0.693147` and isolated limit 1 |

## Results (ref vs got)

Run: `PYTHONPATH=src python3 benchmarks/BEM-TWO-SPHERE-CAPACITANCE/run.py --d-over-a 3.0 --subdivisions 2,3`
(subdivision 2 = 320 panels/sphere, local; subdivision 3 = 1280 panels/sphere, cluster cj14566).
Numbers from `verdict.json` / `result.json`.

| quantity | reference | got (subdiv 2) | rel err | got (subdiv 3) | rel err |
|----------|-----------|----------------|---------|----------------|---------|
| `C_pair/eps0` | 19.030621615284705 | 19.029878399615036 | 3.905e-05 (0.0039%) | 19.030571592948007 | 2.629e-06 (0.00026%) |
| `Q1_diff/eps0` | 19.294034844393586 | 19.292910725675192 | 5.826e-05 (0.0058%) | 19.29396559964639 | 3.589e-06 (0.00036%) |

Both graded quantities are **well below** the 2% acceptance tolerance at every verified resolution
(worst error 0.0058% at subdivision 2).

## Convergence & sensitivity

- **Mesh convergence** (verified ladder, subdivisions 2 → 3): the relative error drops ~15×
  (C_pair: 3.9e-5 → 2.6e-6; Q1_diff: 5.8e-5 → 3.6e-6) for a 4× panel increase, consistent with
  the `O(h^2)`-class convergence of the quadratic-panel formulation. Subdivision 4 (5120
  panels/sphere, ~20484 nodes) is the intended next step but is a multi-hour dense `O(n^3)` solve.
- **Geometry sensitivity** (subdivision 2, `--d-over-a` sweep; numbers from `sensitivity.json`):

  | `d/a` | `C_pair/eps0` | `err_C_pair` | `Q1_diff/eps0` | `err_Q1_diff` | verdict |
  |-------|---------------|--------------|-----------------|---------------|---------|
  | 2.5 (strong interaction) | 18.287137667890793 | 3.736e-05 | 22.346693047168877 | 5.784e-05 | PASS |
  | 3.0 (reference) | 19.029878399615036 | 3.905e-05 | 19.292910725675192 | 5.826e-05 | PASS |
  | 4.0 (weak interaction) | 20.17031618114293 | 3.951e-05 | 16.851364657128464 | 5.281e-05 | PASS |

  The solver tracks the bispherical series across the interaction regime (from strong mutual
  capacitance at `d=2.5a` to near-isolated behaviour at `d=4a`), with worst relative error
  < 6e-5 in all three geometries.

## Reproduction

```bash
# from the repo root
PYTHONPATH=src python3 benchmarks/BEM-TWO-SPHERE-CAPACITANCE/run.py \
    --d-over-a 3.0 --subdivisions 2,3,4
```

Writes `results.json` (per-subdivision raw numbers), `verdict.json` (PASS/FAIL graded on the
worst relative error vs `rel_tol`), and `result.json` (TensorBench `benchmark-result.schema.json`).

## Runtime

- Subdivision 2 (320 panels/sphere, 640 total): **~63 s** wall on the local worker
  (two 1284-node dense exterior Laplace solves + isoparametric area quadrature).
- Subdivision 3 (1280 panels/sphere, 2560 total): **~8 min** wall on the cluster
  (cj14565/cj14566, node n330; two 5124-node dense solves).
- Subdivision 4 (5120 panels/sphere, ~20484 nodes): multi-hour `O(n^3)` dense solve — the
  intended refinement-ladder next step, not run in this round.

## Figures / curves

- `docs/m33726/charge_density_cloud.png` — nodal source-density cloud on the two-sphere mesh
  (subdivision 2, common mode).
- `docs/m33726/sensitivity_curve.png` — `C_pair/eps0` vs `d/a` (exact series vs BEM).
- `docs/m33726/convergence_curve.png` — relative error vs panels per sphere (subdivisions 2, 3).
- Regenerate with `benchmarks/BEM-TWO-SPHERE-CAPACITANCE/gen_figures.py`.

## Limitations

- **Nodal-area lumping**: the total charge is computed with a 1/6-per-node area partition of
  each quadratic element (a 6-point average rule). This is an approximation to the exact
  quadratic integration (which weights only the 3 edge-midpoint nodes); it is accurate to
  < 0.01% on the smooth sphere charge density and is the scheme used in the verified run.
- **Verified resolution**: subdivisions 2 and 3 (320/1280 panels per sphere) were verified
  end-to-end in this round; subdivision 4 remains the multi-hour ladder next step.
- **Scope**: the case covers two *equal* spheres at `d = 3a`; the `--d-over-a` flag extends it
  to any non-touching separation (`d > 2a`), verified here at 2.5 and 4.0.

## Artifacts

| file | contents |
|------|----------|
| `spec.json` | TensorBench benchmark contract (benchmark/workload/metrics/acceptance) |
| `case.json` | case parameters and reference values |
| `run.py` | one-click benchmark runner (writes results/verdict/result JSON) |
| `gen_figures.py` | report-figure generator (cloud + curves) |
| `results.json` | per-subdivision raw numbers (subdivisions 2, 3) |
| `verdict.json` | PASS/FAIL verdict (mission m33726) |
| `audit.json` | independent-review evidence (mission m33687) |
| `sensitivity.json` | `d/a` geometry-sensitivity sweep |
| `result.json` | TensorBench-schema run result |
| `test_single_sphere.py` | single-sphere sanity check (area err 0.0095%, Q err 0.0044%) |
