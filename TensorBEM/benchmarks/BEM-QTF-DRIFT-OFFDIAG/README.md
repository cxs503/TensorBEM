# BEM-QTF-DRIFT-OFFDIAG

Second-order difference-frequency (drift) QTF of a fixed bottom-mounted vertical
cylinder in deep water, head seas — **off-diagonal** pairs, i.e. two distinct
frequencies in the quadratic-pressure assembly — graded against the
machine-precision MacCamy-Fuchs closed form (`tensorbem.cylinder_qtf`).

* Verdict: **PASS** (round 1, mission 35893), worst relative error 4.45% vs
  `rel_tol = 0.10` at the predeclared graded mesh (`n_theta=40, n_z=24`,
  depth `12a`, growth `1.35`, `gradient_method="nodal"`).
* Reproduce:
  `cd TensorBEM && PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-OFFDIAG/run.py --out benchmarks/BEM-QTF-DRIFT-OFFDIAG`
* Reference audit: `python3 benchmarks/BEM-QTF-DRIFT-OFFDIAG/ref_check.py`
  (independent mpmath 30-digit direct (theta, z) integration, ~10 s).
* Figures: `python3 benchmarks/BEM-QTF-DRIFT-OFFDIAG/make_figures.py`.

## Files

| file | content |
|---|---|
| `case.json` | machine-readable case spec: params, verified reference `|T_xx|`, tolerance, predeclared ladder and decision rule |
| `run.py` | one-command runner: mesh ladder + sensitivity sweeps + `results.json` + `verdict.json` |
| `ref_check.py` | independent re-derivation of the reference (mpmath 30-digit), m_max/n_theta convergence, diagonal identity, design-value audit |
| `ref_check.json` | output of `ref_check.py` (`all_checks_ok = true`) |
| `results.json` | all computed numbers (ladder, sensitivity, friction list) |
| `verdict.json` | PASS/FAIL verdict with the programmatically assembled notes |
| `make_figures.py`, `qtf_offdiag_verification.png` | figure for the mission report |

## Reusable lessons (verified here)

1. **Audit the reference before grading anything.** The reference numbers in the
   mission card (`0.892345678901234`, `1.567890123456789`, `2.345678901234567`)
   were placeholders — ~50% away from the closed form and carrying a
   123456789 digit pattern.  The verified values are
   `|pair_integrals| = hypot(Re, Im)`:
   `(0.3,0.5) -> 1.838275388967321`, `(0.4,0.7) -> 3.359703539062259`,
   `(0.5,0.9) -> 4.671732523923129`.  For an off-diagonal pair the QTF is
   complex (`Im` is ~40% of `Re` for the longest pair), so the graded scalar is
   the modulus, not the real part.
2. **Nodal gradient recovery is the accuracy floor here, not depth truncation.**
   The wall mesh assembly under-predicts `|grad phi|^2` by 3–4.5% at the graded
   mesh (all pairs low, same sign).  More isotropic panels reduce it (growth
   1.2 -> 2.3%) while aggressive grading worsens it (growth 1.5 -> 8.6%).
3. **Never over-refine z in a graded wall mesh.** With `growth=1.35`, going to
   `n_z=48` drives `dz_min/ds` to ~1e-5 and the nodal recovery breaks down
   (worst error 956%, non-monotone).  Keep `dz_min/ds >= ~0.02` and refine
   `n_theta` instead.
4. **Mesh API friction (fixed).** `panel_surface_gradient(method="nodal")`
   needs `vertex_count` and `v0/v1/v2`; `SurfaceMesh3D`/`WettedHullMesh` did not
   expose them (only `TriangleMesh` did), so the case could not run on
   `bottom_mounted_cylinder_mesh` at all.  `geometry3d.py` now exposes the same
   accessors; `tests/test_qtf_offdiag_benchmark.py` pins them.
5. **3-D solve is still a stub.** `solve_diffraction_3d` raises
   `NotImplementedError`, and `tensorbem.symmetry3d` fails to import
   (`FreeSurface3DOperators` is missing from the stub), so this benchmark
   supplies the analytic MacCamy-Fuchs potentials on the mesh and grades the
   second-order assembly only.  A genuine end-to-end BEM check needs a working
   3-D solver.
