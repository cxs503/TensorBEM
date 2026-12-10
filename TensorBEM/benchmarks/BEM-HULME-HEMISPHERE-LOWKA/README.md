# BEM-HULME-HEMISPHERE-LOWKA — floating-hemisphere radiation, low-ka anchor

Case: a floating hemisphere (radius `a = 1 m`, flat face flush with the mean free
surface, deep water) forced to oscillate in surge (A11) and heave (A33) at
`ka ∈ {0.05, 0.1, 0.2, 0.5}`.  The added mass is non-dimensionalised as
`A/(ρ·∇)` with `∇ = 2πa³/3` the *exact* displaced volume.  The reference is
Hulme (1982), *J. Fluid Mech.* **121**:443–463, spherical wave-free multipole
expansion, re-derived in `tensorbem.analytic.hulme_hemisphere_radiation` and
evaluated at run time (no printed digit is transcribed anywhere).

Mission 31302 re-verified this anchor and **rewrote** its verdict.

## Artefact inventory (read this before using a number)

| file | status | content |
|---|---|---|
| `case.json` | current (mission 31302) | case spec; the `ref` values and the `tolerance` block are **unchanged** since mission 30601, the `physics` text is corrected and the corrections are listed in the `corrections` block |
| `run.py` | current (mission 31302) | case driver: `nu = ka/a`, interior CHIEF equations, five predeclared gates; writes `results.json` + `verdict.json` |
| `results.json` | current (mission 31302) | graded cells on the case mesh, 256-panel control, ka→0 endpoint probe, reference truncation ladder, the legacy `nu = ka²` control arm, the gate table |
| `verdict.json` | current (mission 31302) | machine verdict (`verdict`, `worst_rel_error`, `gates`, `repro_cmd`) |
| `study_m31302.py` / `study_m31302.json` | current (mission 31302) | independent axis (capytaine 3.1.dev0) and mesh ladder (256/1024/4096) |
| `figures/` | current (mission 31302) | four PNG figures used by the report (`fig1` coefficients vs ka, `fig2` error budget, `fig3` zero-frequency endpoint, `fig4` heave radiation-potential field) |
| `audit.json` | **superseded** (mission 30669) | the mission-30669 audit of the mission-30601 artefacts; it faithfully reproduced the old numbers but could not see that the driver solved the wrong frequency — see the note below |
| `lowka_results.json` | **superseded** (mission 30601) | the old 30601 run output; every number in it belongs to `k = ka²`, not to the declared `ka` |

## The defect this anchor was carrying

`tensorbem.free_surface_solver3d.solve_radiation_3d` takes `nu` as the
**wavenumber** `k` (it forms `omega = sqrt(g*nu)`, and the deep-water dispersion
`omega^2 = g k` gives `nu = k = ka/a`).  The mission-30601 and mission-31029
drivers passed `nu = ka**2`, so they solved the radiation problem at `k = ka²`
— a factor 20 too small at `ka = 0.05` — and then compared the answer with a
reference evaluated at `ka`.  The "4.42 % PASS" of mission 30601 is an artefact
of that mismatch.  With `nu = ka/a` the same solver on the same 1024-panel mesh
reproduces the Hulme series to well under 1 % (see `results.json`).

The zero-frequency endpoint quoted in the 30601 case text (`A33/(ρ∇) → 8/9 =
0.8889`, `A11/(ρ∇) → 0`) is also wrong: the even-mode (rigid-lid) double-body
series gives `0.8309541476` for the heave endpoint and `0.5` for the surge
endpoint (`benchmarks/verified/bem_rigid_lid_hemisphere`), and the analytic
multipole series tends to `0.831537` / `0.500019` at `ka = 1e-4`.  Only the
*documentation* was corrected; the graded reference values and the 5 % gate
were not touched.

## Reproduce

```bash
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py \
    --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py \
    --stage evidence --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py \
    --stage figures --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
python3 -m pytest tests/test_bem_hulme_lowka_first_verification.py -q
```

Report: `docs/m31302/REPORT.md` (mission 31302); platform report id 30511.

## Known gaps left by mission 31302

* the **4096-panel rung** could not be obtained: both cluster nodes abort inside
  the dense complex solve with `malloc(): invalid size (unsorted)` at N=4096
  (jobs cj9946 / cj9953).  The discretisation evidence of this anchor is
  therefore the 256 -> 1024 ladder at both ends of the band plus the
  capytaine referee ladder (self-drift <= 1.27 %); closing the 4096 rung needs
  a fix of the dense solve path in `tensorbem.free_surface_solver3d`, which is
  outside this mission.
* the reference is Hulme's *method* re-derived in-repo, not Hulme's printed
  digits (paywalled).  The third-party capytaine axis and the even-mode
  rigid-lid endpoint series are what make the comparison attributable.
