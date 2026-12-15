# m32338 · BEM-CAUSALITY-KRAMERS-KRONIG · Round 2 status (honest-FAIL)

Mission: 32338 · code `BEM-CAUSALITY-KRAMERS-KRONIG` · round 2 (relay from m32296 round 1 = FAIL)

## Verdict: FAIL (honest) — no fix made this round

`fail_stage`: diagnosis (reproduction + root-cause not reached)
`failure_reason`: session was interrupted before the failure could be reproduced and the
solver root cause diagnosed. No solver/case change was made, no regression test added,
no re-run performed. A PASS cannot be honestly claimed.

## What was done this round

1. Relayed the previous branch: `git merge --no-edit agent/m32296` → clean fast-forward
   (brought in `src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/{case.json,run.py,
   results.json,verdict.json,kkr_errors.png}` and report scripts).
2. Read the case spec (`case.json`), the runner (`run.py`), and the KKR transform
   (`src/tensorbem/causality.py`) in full; inspected the function map of
   `src/tensorbem/free_surface_solver3d.py` (1059 lines).

## What is established (facts, not guesses)

- The KKR transform itself is **not** the suspect. `causality.py` is locked by
  `tests/test_causality.py` against exact causal pairs (sum-of-exponentials memory kernel)
  to <1e-3. The module docstring states the residual reported for a panel solution is a
  statement about the *solution*, not the transform.
- Round-1 numbers (from merged `verdict.json`):
  - Heave:  damping_err = 3.40e-01, mass_err = 1.32e-01, shape_res = 1.48e-01
  - Surge:  damping_err = 1.45e+00, mass_err = 7.23e-01, shape_res = 2.83e-01
  - Tolerance: rel_tol = 0.05 on max{KKR damping, KKR added-mass}.
- These are **systematic** violations (34%–145%), far above any discretisation floor.
  A causal (A,B) pair from a correct radiation solve must satisfy the KK relations to
  within discretisation error. The magnitude therefore points at the **BEM radiation
  solution**, not the post-processing transform.

## Working hypotheses for the root cause (to be tested next round, cheapest first)

The case physics note names the three classic culprits; the error pattern (surge damping
145% ≫ heave damping 34%; added-mass errors smaller than damping errors) is consistent
with a frequency-dependent, mode-dependent defect in the radiation solve:

1. **Green function / free-surface term** — wrong Havelock Green function, missing or
   mis-signed free-surface integral, or wrong depth term in
   `assemble_free_surface_operators_3d`.
2. **Radiation condition** — outgoing-wave condition mis-set (would break causality
   directly, since causality *is* the radiation condition in the time domain).
3. **Coefficient extraction / normalisation** — A(ω), B(ω) pulled from the potential with
   the wrong sign convention, missing hydrostatic/instantaneous part, or wrong
   displacement-mode shape (surge vs heave RAO basis), which would hit surge harder.
4. **Irregular-frequency contamination** — BEM solution jumps at irregular frequencies
   (would show as isolated spikes, less likely given the smooth large bias).

## What was NOT done (explicit)

- Did **not** run `repro_cmd` (full 9-ka × 1024-panel sweep ≈ 15 min CPU; would go to
  cluster_queue per the >10 min rule).
- Did **not** read the actual Green-function / radiation-condition / A-B-extraction code
  in `free_surface_solver3d.py` (only its function map).
- Did **not** identify the root cause, make any fix, add a regression unit test, re-run,
  or rewrite `verdict.json` with a new result.

## Recommended next-round plan (minimal, verifiable)

1. Reproduce: `PYTHONPATH=src python3 src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/run.py --ka 0.1 0.2 0.5 0.8 1.0 1.5 2.0 2.5 3.0 --panels 1024`
   (submit to cluster_queue; do not pin a node).
2. Read the Havelock Green function + radiation condition + A/B extraction in
   `free_surface_solver3d.py`; cross-check against the verified Hulme hemisphere case
   (m30297, `benchmarks/verifie...`) which already passes a radiation/diffraction anchor.
3. Cheapest discriminating test: run a **coarser** sweep (e.g. `--panels 256`, fewer ka)
   to localise whether the violation is mode-specific (surge vs heave) and frequency-
   dependent before spending the full 15 min.
4. Fix the solver core (or case) with a minimal, explainable change; add a regression unit
   test under `tests/` that fails pre-fix and passes post-fix.
5. Re-run, rewrite `verdict.json` (mission_id=32338), report PASS/FAIL honestly.

## Artifacts

- This file: `docs/m32338_bem_causality_kkr_status.md`
- Merged round-1 artifacts (read-only reference):
  `src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG/{case.json,run.py,results.json,verdict.json}`
