# cylinder_translating_added_mass — 64-panel translating-cylinder added mass

Workload id: `cylinder-translating-added-mass-64`

## Physics

A circular cylinder of radius `a = 1.0 m` in an unbounded, inviscid,
incompressible fluid of density `rho = 1025.0 kg/m^3` translates with unit
velocity perpendicular to its axis. The added mass per unit span is known in closed form:

    m_a = rho * pi * a**2 = 3220.132469929538 kg/m

Reference: Lamb, *Hydrodynamics*, 6th ed., Sec. 6.10 (added mass per unit length of a circular
cylinder in an infinite fluid equals the displaced fluid mass). The value is computed from the
formula at run time by `closed_form_added_mass(radius, density)`; no numeric constant is stored.

## One-command reproduction

```bash
PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/run.py \
    --output benchmarks/cylinder_translating_added_mass/result.json
```

Useful flags: `--panels N` (default 64), `--convergence-panels 32 64 128 256`, `--radius`,
`--density`, `--tolerance` (default `0.01`), `--no-crosscheck`.

Tests:

```bash
PYTHONPATH=src python3 -m pytest benchmarks/cylinder_translating_added_mass/tests -q
```

## Method (all reused from the package)

* Geometry: `tensorbem.geometry.regular_polygon(panels, radius)` — inscribed regular polygon.
* Solver: `tensorbem.solver.compute_added_mass_matrix_2d(mesh, density)` — 2-D exterior
  Neumann direct BEM, `(1/2 I - H) phi_j = S (-n_j)` for the surge/heave/roll mode normals,
  `A_ij = -rho * integral(phi_j n_i ds)`.
* Cross-check: `tensorbem.benchmarks.ellipse_added_mass.run` at `semi_major = semi_minor = a`
  (exterior Dirichlet energy integral with the exact trace `phi = -U x`).
* `inscribed_polygon_added_mass(panels, radius, density)` evaluates the Schwarz-Christoffel
  conformal radius of the inscribed polygon (`m = rho * pi * c**2`, the `zeta**-1` term vanishes
  by n-fold symmetry) as an informational discrete-geometry reference.

## Result (64 panels)

| quantity | value |
|---|---|
| added mass per unit span | 3220.116468 kg/m |
| closed form `rho*pi*a^2` | 3220.132470 kg/m |
| relative error | 4.969e-06 |
| criterion `relative_error <= 0.01` | **PASS** |
| symmetry error (max abs of A - A^T) | 1.96e-13 |
| condition number | 2.050 |
| max relative residual | 3.84e-16 |
| inscribed-polygon area / circle area | 0.99839439 |

Convergence (numbers from `result.json`):

| panels | added mass [kg/m] | rel. error vs `rho*pi*a^2` | inscribed-polygon ref. [kg/m] | rel. error vs polygon | cond |
|---|---|---|---|---|---|
| 32 | 3220.016031 | 3.616e-05 | 3199.951983 | 6.270e-03 | 2.103 |
| 64 | 3220.116468 | 4.969e-06 | 3215.021209 | 1.585e-03 | 2.050 |
| 128 | 3220.130373 | 6.512e-07 | 3218.846817 | 3.988e-04 | 2.025 |
| 256 | 3220.132202 | 8.335e-08 | 3219.810105 | 1.000e-04 | 2.012 |

Observed error order against the closed form: **2.86**.

Cross-check (exterior Dirichlet energy integral, same 64-panel mesh):
`3209.816188 kg/m`, relative error vs closed form `3.204e-03`,
relative gap to the primary solver `3.199e-03`.

## Caveats

* The mesh is an *inscribed* polygon, whose exact added mass is
  `3215.021209 kg/m`
  (1.587e-03 below the circle value). The panel-discretisation error
  of the solver sits at the same magnitude on the opposite side, so the error against
  `rho*pi*a^2` is smaller than either effect alone. Both references are reported so this
  cancellation is visible; the grading reference is always the closed form `rho*pi*a^2`.
* `verdict.json` also lists a previously recorded measurement of `3225.3250921803083 kg/m`
  (offset `+1.61e-3` from the closed form) for comparison only. This workload does not
  reproduce it and it is not part of any criterion; the offset is of the same magnitude as the
  polygon chord deficit, i.e. consistent with a different mesh/geometry convention.
* Older runs may have used a different number of panels; only the reported
  `result.json` numbers are authoritative for this workload.

## Files

| file | role |
|---|---|
| `run.py` | workload driver: 64-panel solve, convergence ladder, cross-check, verdict |
| `result.json` | machine-readable output of the reproduction command (source of every number) |
| `verdict.json` | PASS/FAIL verdict derived from `result.json` |
| `case.json` | repository-side case specification (parameters, reference, tolerance) |
| `geometry_audit.py` / `geometry_audit.json` | discrete-geometry audit: edge subdivision of the same 64-gon vs the conformal-radius reference |
| `make_figures.py` / `convergence.png` | figure drawn from `result.json` |
| `tests/test_cylinder_translating_added_mass.py` | unit tests (symmetry, rho linearity, a^2 scaling, convergence, cross-check, CLI) |
