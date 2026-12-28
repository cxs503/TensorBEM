# REPORT W1-AG-02A — translating-cylinder added mass workload (64 panels)

Workload directory: `benchmarks/cylinder_translating_added_mass/`
Workload id: `cylinder-translating-added-mass-64`
One-command reproduction:

```bash
PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/run.py \
    --output benchmarks/cylinder_translating_added_mass/result.json
```

All numbers in this report are injected from `benchmarks/cylinder_translating_added_mass/result.json`
and `benchmarks/cylinder_translating_added_mass/geometry_audit.json`; nothing is hand-copied.

## 1. Case introduction (physics, geometry, parameters)

A circular cylinder of radius `a = 1.0 m` in an unbounded, inviscid,
incompressible fluid of density `rho = 1025.0 kg/m^3` translates with unit
velocity perpendicular to its axis. The added mass per unit span has the exact closed form

    m_a = rho * pi * a**2 = 3220.132469929538 kg/m

(Lamb, *Hydrodynamics*, 6th ed., Sec. 6.10: the added mass per unit length of a circular cylinder
in an infinite fluid equals the displaced fluid mass). The reference is evaluated from the formula
at run time by `closed_form_added_mass(radius, density)`; no numeric constant is stored in the
workload.

| parameter | value |
|---|---|
| radius `a` | 1.0 m |
| density `rho` | 1025.0 kg/m^3 |
| panels (headline) | 64 |
| panels (convergence study) | 32, 64, 128, 256 |
| motion | translation perpendicular to the axis (`x`; `y` for symmetry) |
| geometry | inscribed regular polygon (`tensorbem.geometry.regular_polygon`) |
| solver | `tensorbem.solver.compute_added_mass_matrix_2d` |
| criterion | relative error vs `rho*pi*a^2` <= 0.01 |

## 2. Method (what was done, with which code)

Formulation. The added mass follows from the 2-D exterior Neumann problem for the rigid-body mode
potential: `d(phi_j)/dn = n_j` on the body, `phi_j -> 0` at infinity, and
`A_ij = -rho * integral(phi_j n_i ds)`.

Reused code (nothing physical was re-implemented):

* `tensorbem.geometry.regular_polygon(panels, radius)` — the inscribed regular polygon mesh.
* `tensorbem.solver.compute_added_mass_matrix_2d(mesh, density)` — 2-D direct BEM assembly of the
  single-layer matrix `S` and double-layer matrix `H`, solve of `(1/2 I - H) phi_j = S (-n_j)` for
  the surge/heave/roll mode normals, and the added-mass matrix `A_ij`. The workload reads
  `A_xx` (and `A_yy`, `A_xy`, `A_roll` as diagnostics).
* `tensorbem.benchmarks.ellipse_added_mass.run` at `semi_major = semi_minor = a` — an independent
  formulation on the same mesh family (exterior Dirichlet solve with the exact trace `phi = -U x`,
  added mass from the boundary energy integral using the computed flux).
* `inscribed_polygon_added_mass` (new, in `run.py`) — the exact added mass of the inscribed
  polygon itself from its Schwarz–Christoffel conformal radius:
  `m = rho * pi * c**2`, with `c = a / (1 - J)`, `J = integral_1^inf [(1 - t**-n)**(2/n) - 1] dt`.
  The first-order Laurent coefficient vanishes by n-fold symmetry, so the translational added mass
  is isotropic. Carried only as an informational discrete-geometry reference.

Reconciliation with existing cases in the repository. A repository search for added-mass cases
found `src/tensorbem/benchmarks/ellipse_added_mass.py` (translating elliptic cylinder, same
exterior 2-D physics) and the finite-depth / vertical-cylinder benchmarks
`benchmarks/BEM-CYL-FREE-SURFACE-ADDED` and `benchmarks/BEM-CYL-SWAY-DEEP` (free-surface or
vertical-cylinder radiation problems, not the unbounded 2-D circle). The new workload therefore is a
thin driver (mesh + solver call + closed-form grading) that reuses the existing solver and the
existing ellipse driver for the cross-check; no existing file was modified and no existing case
behaviour changed.

Flow: `run.py` builds the mesh, solves the 3x3 added-mass matrix at the headline panel count (x and
y), solves the convergence ladder 32, 64, 128, 256,
evaluates the inscribed-polygon reference per panel count, runs the Dirichlet-energy cross-check at
the headline count, and writes `result.json` plus a PASS/FAIL verdict. `make_figures.py` draws
`convergence.png` from `result.json`. `geometry_audit.py` performs the edge-subdivision audit in
`geometry_audit.json`.

## 3. Results (numeric tables)

Headline result (64 panels, motion along x; `x`/`y` symmetry check in `result.json`):

| quantity | value |
|---|---|
| added mass per unit span (BEM, 64 panels) | 3220.116468 kg/m |
| closed form `rho*pi*a^2` | 3220.132469929538 kg/m |
| relative error | 4.969e-06 |
| symmetry error `max|A - A^T|` | 1.96e-13 |
| `A_yy / A_xx - 1` | 4.24e-16 |
| `max|A_xy, A_yx|` | 1.46e-13 |
| condition number | 2.0503 |
| max relative residual | 3.84e-16 |
| inscribed-polygon area / circle area | 0.99839439 |

Convergence table (each row from `result.json`):

| panels | added mass [kg/m] | rel. error vs `rho*pi*a^2` | inscribed-polygon ref. [kg/m] | rel. error vs polygon | cond | max rel. residual |
|---|---|---|---|---|---|---|
| 32 | 3220.016031 | 3.616e-05 | 3199.951983 | 6.270e-03 | 2.1033 | 2.39e-16 |
| 64 | 3220.116468 | 4.969e-06 | 3215.021209 | 1.585e-03 | 2.0503 | 3.84e-16 |
| 128 | 3220.130373 | 6.512e-07 | 3218.846817 | 3.988e-04 | 2.0248 | 5.29e-16 |
| 256 | 3220.132202 | 8.335e-08 | 3219.810105 | 1.000e-04 | 2.0123 | 5.50e-16 |

Observed error order against the closed form, from the first two rows of the ladder: 2.86
(panel error vs the discrete polygon scales as `n^-2`; the closed-form error is steeper because of
the cancellation described in section 5).

Cross-check with the independent exterior Dirichlet energy integral (64 panels):

| quantity | value |
|---|---|
| added mass [kg/m] | 3209.816188 |
| rel. error vs closed form | 3.204e-03 |
| rel. gap vs primary solver | 3.199e-03 |

Edge-subdivision audit of the same 64-gon geometry (`geometry_audit.json`):

| edge subdivisions k | panels | added mass [kg/m] | rel. error vs `rho*pi*a^2` | rel. error vs inscribed polygon |
|---|---|---|---|---|
| 1 | 64 | 3220.116468 | 4.969e-06 | 1.585e-03 |
| 2 | 128 | 3216.396113 | 1.160e-03 | 4.277e-04 |
| 3 | 192 | 3215.678426 | 1.383e-03 | 2.044e-04 |
| 5 | 320 | 3215.301539 | 1.500e-03 | 8.719e-05 |
| 7 | 448 | 3215.195167 | 1.533e-03 | 5.411e-05 |

Informational comparison with the historically recorded measurement (not a criterion, not
reproduced by this workload):

| source | added mass [kg/m] | offset vs `rho*pi*a^2` |
|---|---|---|
| this workload (64 panels, BEM) | 3220.116468 | +4.969e-06 |
| historically recorded value | 3225.325092 | +1.613e-03 |

The historical value sits `+1.613e-03` (about 1.6e-3) above the closed form, i.e. the same
order as the inscribed-polygon chord deficit `-1.587e-03` of the
64-panel mesh. The offset is consistent with a different geometry/discretisation convention
(circumscribed vs inscribed panel geometry, or a different panel count/trace convention); that
attribution is an inference, not a verified fact, and the historical number is not used anywhere in
this workload's grading.

## 4. Figure

`benchmarks/cylinder_translating_added_mass/convergence.png` (generated by `make_figures.py` from
`result.json`): left panel is the log-log relative error versus panel count for both references
(closed form and inscribed polygon) together with the 1% criterion line and `n^-2` / `n^-3` guide
slopes; right panel plots `(m_a / (rho*pi*a^2) - 1) x 1e3` for the BEM solve and for the exact
inscribed polygon, making the error decomposition of section 5 visible.

## 5. Notes, caveats and limits

* **Error cancellation on the headline number (important).** The 64-panel mesh is an *inscribed*
  polygon, whose exact added mass is 3215.021209 kg/m,
  i.e. 1.587e-03 below `rho*pi*a^2`. The panel
  discretisation error of the solver at 64 panels is `+1.585e-03`
  relative to that polygon, of the same magnitude and opposite sign, so the error against the ideal
  circle is only 4.969e-06. Both references are reported; the grading reference is
  the closed form as specified. Under *either* reference the 64-panel error is below 1%
  (1.585e-03 against the discrete polygon), so the PASS does not depend
  on the cancellation.
* **Inscribed vs circumscribed geometry.** Because the chord deficit is `O(n^-2)` and the panel
  error is `O(n^-2)` with nearly equal constants, the closed-form error decays faster (`~n^-3`
  observed, order 2.86) than the discretisation error of either
  ingredient. Do not read the fast closed-form decay as a general convergence rate.
* **Which code carries the physics.** The workload is a driver; the physical content is the
  existing `compute_added_mass_matrix_2d` and the existing ellipse/cylinder exterior solvers. The
  only new numerical routine is `inscribed_polygon_added_mass` (conformal-radius integral, checked
  by quadrature-node/limit refinement and against the edge-subdivision audit above, which approaches
  it from above: 3215.195167 kg/m at
  k=7 vs 3215.021209 kg/m).
* **Roll mode.** `A_roll` of a regular polygon is zero by symmetry; it is only checked as a
  diagnostic (magnitude below `1e-9 * A_xx`), not used as evidence.
* **Scope.** Not touched: other benchmarks, BEM core, solver assembly, free-surface/depth features.
  The workload is not tied to any external case-registry entry; the repository-side case spec is
  `benchmarks/cylinder_translating_added_mass/case.json`.
* **Numerical hygiene.** `inscribed_polygon_added_mass` evaluates `(1 - t**-n)**(2/n) - 1` through
  `expm1((2/n) log1p(-t**-n))` to avoid catastrophic cancellation at large `t`; without that the
  integral loses about 1e-5 relative accuracy.

## 6. Error verdict

| quantity | reference | achieved error | criterion | verdict |
|---|---|---|---|---|
| added mass per unit span, 64 panels | closed form `rho*pi*a^2 = 3220.132470` kg/m | 4.969e-06 | <= 1% | PASS |
| added mass per unit span, 64 panels | exact inscribed polygon `3215.021209` kg/m | 1.585e-03 | <= 1% (diagnostic) | PASS |
| added mass per unit span, 64 panels | closed form (independent Dirichlet energy formulation) | 3.204e-03 | <= 1% (diagnostic) | PASS |

Is the key quantity below 3%? **Yes** — the relative error of the 64-panel added mass against the
closed form is 4.969e-06, far below 3% (and below 1%), and the discrete-polygon
diagnostic is 1.585e-03, also below 1%. Overall verdict:
**PASS**.

## Adversarial review of this change (self-review, same author)

Reviewed artifacts: `benchmarks/cylinder_translating_added_mass/` at the commit that adds the
workload (`run.py`, `result.json`, `verdict.json`, `case.json`, `README.md`, `make_figures.py`,
`geometry_audit.py`, `tests/`).

Independence limitations: this review was written by the same author in the same session; no
second agent independently reproduced the numbers. The consumed timing/solver numbers all come
from the repository's own solver, so the "cross-check" is an independent *formulation* (Dirichlet
energy integral vs Neumann added-mass matrix) and an independent *reference* (Schwarz–Christoffel
conformal radius), not an independent *codebase*.

Scope and checks performed: reran the workload end-to-end from a clean command line; ran the new
unit tests; ran the existing `tests/test_ellipse_benchmark.py` (unchanged) to confirm the reused
driver still passes; ran the edge-subdivision audit; verified closed-form reference is computed
from `rho*pi*a^2` at run time; checked input validation (`panels < 3`, non-positive radius/density,
unknown axis, negative tolerance); verified determinism and CLI output schema; scanned all new
files with the site-information gate (all return `[]`).

Severity-ranked findings:

1. *Medium (confirmed, disclosed).* The headline 4.969e-06 error understates the discretisation error
   of the mesh: the solver's own error against the inscribed polygon is 1.585e-03, cancelled by the
   polygon chord deficit 1.587e-03. Impact: a reader could misread the convergence rate. Status:
   documented in README and section 5, both references reported, criterion also met under the
   polygon reference. No code change needed.
2. *Low (confirmed).* A first draft of `inscribed_polygon_added_mass` computed
   `(1 - t**-n)**(2/n) - 1` directly, which suffers cancellation for large `t` and shifts the
   reference by ~1e-5 relative. Fixed with `log1p`/`expm1`; quadrature is invariant to node count
   (128/256/512) and upper limit (t = 3/4/6) at 1e-12 relative.
3. *Low (confirmed, non-blocking).* The historical value 3225.3250921803 is only juxtaposed;
   its causal attribution (geometry convention) is unverified and is labelled as inference.
4. *Low (open).* The CLI subprocess test inherits the parent environment for `PYTHONPATH`; a test
   runner that strips `PYTHONPATH` would need the environment set explicitly (the workload itself
   inserts `src` into `sys.path`, so this affects only the test harness).

Checks not run (`not_run`, not passed): full repository test suite; a third-party/independent BEM
code for the circle added mass; convergence ladder beyond 256 panels; no image-integrity or
cross-repository case-registration check was performed because this change adds no registry entry.

Overstated-claim audit: the README states the criterion as met (4.969e-06 <= 1%), which is directly
supported by `result.json`; the "reuses existing solver" claim maps to concrete functions listed in
section 2; the discrete-polygon reference is labelled informational and is not claimed to be the
case definition; nothing in the repository text claims a specific field/accuracy beyond the
measured numbers.

Disposition: **approve with notes** — the notes being findings 1 and 4, which are documentation and
test-harness items rather than correctness defects. No blocking correctness defect found in the
workload surface; re-run evidence is in `result.json`, `verdict.json` and `geometry_audit.json`.
