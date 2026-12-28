# REVIEW W1-AG-02A — cross-model review of the translating-cylinder added-mass workload (PR #1454)

Review anchor: `RV-W1-02A`
Reviewed commit: `3b730fb9` (merge of PR #1454, `e3fabd00`), 10 files, +1339 lines.
Reviewer role: independent cross-model review (different implementation, same physics).
All reviewed files were read-only; the only new files are this report, the machine-readable
verdict (`review_w1_ag02a.json`) and the independent recomputation script
(`check_review_w1_ag02a.py`).

## 1. Review object

PR #1454 adds a benchmark workload for the added mass per unit span of a translating circular
cylinder (2-D, unbounded, inviscid fluid), discretised on an *inscribed* regular 64-gon:

| file | role |
|---|---|
| `benchmarks/cylinder_translating_added_mass/run.py` | workload driver: mesh + solver call + closed-form grading + convergence ladder |
| `benchmarks/cylinder_translating_added_mass/README.md` | one-command reproduction + result table |
| `benchmarks/cylinder_translating_added_mass/case.json` | case spec (physics, params, reference, tolerance) |
| `benchmarks/cylinder_translating_added_mass/result.json` | machine-readable result (primary + convergence + verdict) |
| `benchmarks/cylinder_translating_added_mass/verdict.json` | machine-readable verdict |
| `benchmarks/cylinder_translating_added_mass/geometry_audit.py` / `.json` | edge-subdivision audit separating geometry vs discretisation error |
| `benchmarks/cylinder_translating_added_mass/make_figures.py` | convergence figure generator |
| `benchmarks/cylinder_translating_added_mass/tests/test_cylinder_translating_added_mass.py` | 13 invariant/criterion tests |
| `docs/research/REPORT_W1-AG-02A.md` | six-section report |

Physics: `m_a = rho*pi*a**2` (Lamb, Hydrodynamics, 6th ed., Sec. 6.10), `a = 1.0 m`,
`rho = 1025.0 kg/m^3` → `3220.132469929538 kg/m`. Solver: exterior Neumann 2-D BEM
`(1/2 I - H) phi = S(-n)`, `A_xx = -rho * sum(n_x L phi)`.

## 2. How the review was done

Two independent recomputation paths, both run on this machine (CPU-seconds, no remote compute):

1. **One-command reproduction (path a).** The README command was run verbatim:
   `PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/run.py --output <tmp>`
   → 64-panel `added_mass_per_unit_span = 3220.1164680758525`, `relative_error = 4.969315341765652e-06`,
   verdict `PASS`. This is bit-identical to the checked-in `result.json` (the shipped test
   `test_checked_in_artifacts_match_a_fresh_solve` also asserts this at `rel=1e-13`).

2. **Independent constant-panel BEM (path b).** `docs/research/check_review_w1_ag02a.py` is a
   self-contained solver that **does not import** `tensorbem.solver` / `tensorbem.geometry` or any
   reviewed module. It re-derives from first principles (numpy only): the regular-polygon mesh,
   the analytic single-layer `S_ij = (1/2pi) int ln(1/r) ds` and double-layer
   `H_ij = (1/2pi) int (n.(x-y))/|x-y|^2 ds` panel integrals, the exterior system
   `(1/2 I - H) phi = S(-n_x)`, and `A_xx = -rho * sum(n_x L phi)`. It also re-derives the exact
   inscribed-polygon reference from the Schwarz-Christoffel conformal radius
   (`c = a/(1-J)`, `J = int_1^inf [(1-t^-n)^(2/n)-1] dt`, Gauss-Legendre quadrature) and fits the
   log-log error order of the 32/64/128/256 ladder.

   The independent solver reproduces the reviewed solver to machine precision
   (64-panel value `3220.116468075852` vs `3220.1164680758525`, relative error
   `4.969315341906872e-06` vs `4.969315341765652e-06`, condition number `2.0503304255109174` vs
   `2.050330425510918`), which is the strongest possible cross-validation: two independent
   implementations of the same physical problem agree to ~1e-15.

3. **Test suite.** All 13 shipped tests were run (plain-python driver, since the reviewed files are
   read-only) and all passed; the same suite also passed when submitted through the compute gate
   (exit code 0). A reverse check (deliberately broken answer in a temporary copy) confirmed the
   tests go red: perturbing the closed-form reference by 10% → relative error 11.1% → assertion
   fails; forcing the solver output to 3000 kg/m → 6.8% → fails; breaking `A_xy` symmetry →
   symmetry error 1.0 → fails.

4. **Reuse / provenance / hygiene checks.** `git show --stat` on the merge commit, `grep` for the
   reused symbols with file:line, a repository search for same-physics cases, and a site-gate scan
   of every new text file.

## 3. Recomputed numbers (claim × executor value × reviewer value × verdict)

| # | claim | executor value | reviewer (independent) value | verdict |
|---|---|---|---|---|
| A1 | 64-panel rel. error vs `rho*pi*a^2` | `4.969315341765652e-06` | `4.969315341906872e-06` (independent BEM); both `4.97e-06` | **PASS** |
| A1 | `<= 1%` criterion | `PASS` | `PASS` (4.97e-06 << 0.01) | **PASS** |
| A2 | 32-panel added mass | `3220.016031316842` | `3220.0160313168417` | **PASS** |
| A2 | 64-panel added mass | `3220.1164680758525` | `3220.116468075852` | **PASS** |
| A2 | 128-panel added mass | `3220.1303728479356` | `3220.130372847936` | **PASS** |
| A2 | 256-panel added mass | `3220.132201526954` | `3220.132201526956` | **PASS** |
| A2 | error order (log-log slope) | `2.8632586112702283` (reported "2.86") | `2.8632586112348637` (32→64); `2.931784133534507` (64→128) | **PASS** |
| A3 | `regular_polygon` reused | `src/tensorbem/geometry.py:207` | same, called at `run.py:149` | **PASS** |
| A3 | `compute_added_mass_matrix_2d` reused | `src/tensorbem/solver.py:379` | same, called at `run.py:150` | **PASS** |
| A4 | historical value `3225.3250921803083` | `+1.613e-3` vs closed form | reproduced by `cylinder_added_mass.run(64)` = `3225.325092180308` (rel err `1.6125e-3`) | **PASS** |
| A5 | tests assert real invariants | 13 tests | 13/13 pass; reverse check goes red on broken answer | **PASS** |
| A6 | no duplicate same-physics case | — | only unbounded 2-D translating-cylinder case in `benchmarks/`; same-physics `cylinder_added_mass` (different formulation) explicitly reconciled | **PASS** (note) |
| A7 | PR title matches task book | `[锚点=W1-AG-02A] bench: add the translating-cylinder added-mass workload (64 panels) with a closed-form reference` | identical in merge-commit body | **PASS** |
| A7 | site-gate scan of new text files | — | `[]` for all 10 PR files | **PASS** |

Convergence ladder (independent BEM, this review):

| panels | added mass [kg/m] | rel. err vs `rho*pi*a^2` | inscribed-polygon ref [kg/m] | rel. err vs polygon | cond |
|---|---|---|---|---|---|
| 32 | 3220.0160313168417 | 3.615957224849103e-05 | 3199.9519829166893 | 6.270109210158969e-03 | 2.103309600312263 |
| 64 | 3220.116468075852 | 4.969315341906872e-06 | 3215.0212092548877 | 1.5848289915776927e-03 | 2.0503304255109174 |
| 128 | 3220.130372847936 | 6.512407863078955e-07 | 3218.84681702002 | 3.987626317379382e-04 | 2.0248495990182516 |
| 256 | 3220.132201526956 | 8.3351409981593e-08 | 3219.810105016509 | 1.0003587166371189e-04 | 2.0123477297728414 |

## 4. Figure

The reviewed workload ships a figure generator (`make_figures.py`) that reads `result.json` and
writes `convergence.png` (log-log relative error vs panel count with the 1% criterion line and
`n^-2`/`n^-3` guide slopes, plus the error-decomposition panel). The generator was run during this
review and produced a valid 122 KB PNG from the checked-in numbers; the PNG is a generated
artifact and is not part of the PR's committed files. This review's own figure is the
convergence table above (all numbers from the independent run); a separate figure is not needed
because the two independent implementations agree to machine precision and the convergence
behaviour is fully captured by the table and the fitted slopes.

## 5. Notes, caveats and limits

* **Error cancellation on the headline number (confirmed, not a defect).** The 64-panel mesh is an
  *inscribed* polygon whose exact added mass is `3215.0212092548877` (1.587e-3 below the circle);
  the panel-discretisation error of the solver at 64 panels is `+1.585e-3` relative to that
  polygon, of the same magnitude and opposite sign, so the error against `rho*pi*a^2` is only
  `4.97e-6`. Under *either* reference the 64-panel error is below 1% (1.585e-3 vs the discrete
  polygon), so the PASS does not depend on the cancellation. The report states this explicitly and
  reports both references — good practice.
* **The fast closed-form decay is not a general convergence rate.** The closed-form error decays
  as ~`n^-2.86` (32→64) / ~`n^-2.93` (64→128) because the chord deficit and the panel error have
  nearly equal `O(n^-2)` constants that cancel; the discretisation error of either ingredient alone
  is `O(n^-2)`. The report's caveat ("do not read the fast closed-form decay as a general
  convergence rate") is correct and confirmed by the independent fit.
* **Historical-value attribution.** The `+1.613e-3` offset of the historical value
  `3225.3250921803083` is real and reproducible: it comes from `tensorbem.benchmarks.cylinder_added_mass.run`
  (an *interior* Dirichlet-to-Neumann formulation with the exact circular trace
  `phi = -U*a*cos(theta)` via `solve_laplace_dirichlet`), which is a different formulation from the
  new workload's *exterior* Neumann BEM — not a different mesh (both use the same inscribed 64-gon).
  The report labels the attribution "an inference, not a verified fact", which is honest; the
  concrete code basis for the difference is now documented here.
* **Ledger-case relationship (minor gap).** The report's reconciliation section names the
  in-repo same-physics case (`cylinder_added_mass`, `ellipse_added_mass`) and the
  different-physics radiation cases (`BEM-CYL-FREE-SURFACE-ADDED`, `BEM-CYL-SWAY-DEEP`), but it
  does not explicitly name the parked ledger case `BEM-2D-CYL-RADIATION` (deep-water 2-D cylinder
  *radiation* — surge/heave added mass & damping vs analytical, Ursell). That case is a different
  physics (oscillatory radiation with a free surface, not unbounded translation) and is parked, so
  the new workload is not a duplicate of it; a one-sentence explicit reference would close the gap.
  Non-blocking.
* **Scope of the review.** The independent BEM re-derives the same constant-panel formulation as
  the reviewed solver (midpoint collocation, analytic panel integrals), so agreement to ~1e-15
  validates the *implementation* of that formulation. It does not independently validate the
  physical adequacy of the constant-panel BEM for this problem beyond the closed-form reference
  (which is exact for the circle) and the exact polygon reference (which is exact for the
  discrete geometry); both are confirmed. The `inscribed_polygon_added_mass` conformal-radius
  routine was re-derived independently and matches the checked-in values to ~1e-13.
* **Not run / not checked.** The GitHub API patch fetch was not used (the local object store
  contains the merge commit and its full diff, which is sufficient). No remote compute was used;
  all numbers are from local CPU-seconds runs.

## 6. Per-claim verdict and overall disposition

| claim | verdict | evidence |
|---|---|---|
| A1 (64-panel error 4.97e-06, <=1%) | **PASS** | two independent implementations agree to ~1e-15; both `4.97e-06` |
| A2 (convergence table + error order) | **PASS** | independent ladder matches to ~1e-13; fitted slope 2.86 (32→64) matches report |
| A3 (reuse of `regular_polygon`, `compute_added_mass_matrix_2d`) | **PASS** | symbols exist on main (`geometry.py:207`, `solver.py:379`) and are called (`run.py:149-150`) |
| A4 (historical-value comparison objective, source explained) | **PASS** | historical value reproduced by its own runner; difference is a different formulation (interior Dirichlet vs exterior Neumann); report labels it "inference" |
| A5 (tests assert real invariants) | **PASS** | 13/13 pass; reverse check (broken reference / broken solver / broken symmetry) all go red |
| A6 (no duplicate case; ledger relationship) | **PASS** (with note) | no same-physics case in `benchmarks/`; same-physics `cylinder_added_mass` is a different formulation and is reconciled; parked `BEM-2D-CYL-RADIATION` (different physics) not named explicitly — minor documentation gap |
| A7 (title verbatim; site-gate clean; no mock/fake) | **PASS** | title matches task book in merge-commit body; `site_gate.scan_strict` = `[]` for all 10 files; all numbers reproducible from a fresh run |

**Overall disposition: APPROVE.** All seven claims are verified (6 PASS, 1 PASS-with-note). No
blocking correctness or security issue was found. The only suggestion is non-blocking: add one
sentence to the report's reconciliation section explicitly stating that the parked
`BEM-2D-CYL-RADIATION` ledger case (deep-water cylinder radiation) is a different physics and is
not duplicated by this workload. The headline number — 64-panel added mass
`3220.1164680758525 kg/m`, relative error `4.969315341765652e-06` vs `rho*pi*a^2` — is confirmed
by an independent implementation to machine precision.
