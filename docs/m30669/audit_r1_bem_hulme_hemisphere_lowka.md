# Independent Audit R1 — BEM-HULME-HEMISPHERE-LOWKA (m30669)

**Headline: FAIL** — the m30601 PASS verdict is not reproducible against the
task-spec reference (rigid-lid 8/9 = 0.8889); the spec reference itself is
unverified (the true floating-hemisphere ka→0 limit is **0.831**, not 0.8889),
and the m30601 config silently substituted the Hulme(1982) ka=0.05 value
(0.87637) for the spec reference without documenting the mismatch.

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

**Case**: Hulme floating-hemisphere radiation, ka→0 added-mass limit vs
rigid-lid result (TensorBEM, anchor `BENCH-BEM-HULME-HEMISPHERE-LOWKA`).

**Physics**: A hemisphere of radius a = 1 m floats with its flat face flush on
the mean free surface in infinite-depth water, forced to oscillate in surge
(A11) and heave (A33). At ka→0 the free-surface condition degenerates to the
rigid-lid (`dφ/dz = 0` on z=0), and the added mass should approach the
rigid-lid limit.

**Task-spec reference** (the quantity the benchmark is supposed to verify):

| quantity | spec value | spec source |
|---|---|---|
| A33/(ρ·∇) at ka→0 | **8/9 = 0.8889** | "rigid-lid hemisphere added mass: A33 = (8/9)·ρ·(2πa³/3) = (16/27)πρa³; A33/(ρ∇) = 8/9" |
| A11/(ρ·∇) at ka→0 | **0** | "symmetry:surge added mass … zero at ka=0" |
| tolerance | rel 5% | "A33/(ρ∇) at ka=0.05 vs rigid-lid limit 8/9" |

**m30601 config** (what was actually run and committed):

| quantity | m30601 ref | source |
|---|---|---|
| A33/(ρ·∇) at ka=0.05 | **0.876370** | `hulme_hemisphere_radiation(ka=0.05, n_terms=144)` |
| A11/(ρ·∇) at ka=0.05 | **0.510235** | same |
| tolerance | rel 5% | "vs Hulme (1982) reference" |

**Parameters** (both runs): a=1.0 m, ρ=1025 kg/m³, g=9.80665 m/s²,
∇ = 2πa³/3 = 2.094395 (exact), mesh = 1024 constant panels
(subdivisions=4), ka ∈ {0.05, 0.1, 0.2, 0.5}, modes = [surge, heave].

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

Independent audit (this mission, m30669):

1. **Merge** `agent/m30601` into `agent/m30669` (fast-forward, 6 new files:
   case.json / run.py / results.json / verdict.json / lowka_results.json /
   run_benchmark.py).
2. **Rerun** the BEM solver exactly as the m30601 `run.py` does — 1024-panel
   `hemisphere_hull_mesh(subdivisions=4)`, `solve_radiation_3d(mesh, nu=ka²,
   modes=[0,2], …)` for ka = 0.05/0.1/0.2/0.5 — and independently re-derived
   A11/(ρ∇) and A33/(ρ∇) from the raw added-mass matrix (no reuse of the
   committed results.json).
3. **Reference cross-check**: re-evaluated `hulme_hemisphere_radiation` at
   n_terms = 48/96/144 and at ka→0 (0.0001/0.001/0.005/0.01/0.02/0.03/0.05),
   and compared against the repo's own rigid-lid benchmark
   (`benchmarks/verified/bem_rigid_lid_hemisphere*`, even-mode double-body
   Legendre series).
4. **Tamper scan**: `git diff main...HEAD` — all 6 files are new; no
   modification of existing reference/tolerance files; no hardcoded "got".
5. **Verdict**: computed rel_error against (a) the spec 8/9 reference,
   (b) the m30601 Hulme ka=0.05 reference, (c) the true rigid-lid limit
   0.831.

Tool chain: local BEM solve (35–47 s per ka on this host) + analytic
multipole reference + repo rigid-lid benchmark. No figures are produced in
this audit: it is a config/reference/verdict verification, not a new field
simulation; the comparison tables below are the evidence.

## ③ 计算结果（数字表，程序化注入零手抄）

Independent rerun (all values match m30601 `results.json` to 1e-10):

| ka | A11/(ρ∇) got | A33/(ρ∇) got | Hulme ref A11 | Hulme ref A33 | err A11 | err A33 |
|---|---|---|---|---|---|---|
| 0.05 | 0.498755 | 0.837624 | 0.510235 | 0.876370 | 2.25 % | 4.42 % |
| 0.10 | 0.500178 | 0.851840 | 0.522322 | 0.862736 | 4.24 % | 1.26 % |
| 0.20 | 0.506260 | 0.873269 | 0.551533 | 0.793834 | 8.21 % | 10.01 % |
| 0.50 | 0.565610 | 0.753269 | 0.643897 | 0.586085 | 12.16 % | 28.53 % |

Reference-limit cross-check (analytic `hulme_hemisphere_radiation`, n=144):

| ka | A33/(ρ∇) | A11/(ρ∇) |
|---|---|---|
| 0.0001 | 0.831537 | 0.500019 |
| 0.001 | 0.835014 | 0.500188 |
| 0.005 | 0.845035 | 0.500945 |
| 0.01 | 0.853590 | 0.501907 |
| 0.02 | 0.864813 | 0.503880 |
| 0.03 | 0.871433 | 0.505925 |
| 0.05 | 0.876370 | 0.510235 |
| 0.10 | 0.862736 | 0.522322 |
| 0.20 | 0.793834 | 0.551533 |

Repo rigid-lid benchmark (`bem_rigid_lid_hemisphere`, even-mode series):
**rigid_lid_added_mass_dimless = 0.830954** (pressure-release endpoint = 0.5).

## ④ 对照表（ref vs got + 误差打勾叉）

| comparison | ref | got (ka=0.05) | rel err | ≤5 % ? |
|---|---|---|---|---|
| vs **spec** rigid-lid 8/9 | 0.888889 | 0.837624 | **5.77 %** | ✗ FAIL |
| vs **m30601** Hulme ka=0.05 | 0.876370 | 0.837624 | **4.42 %** | ✓ PASS |
| vs **true** rigid-lid 0.831 | 0.830954 | 0.837624 | **0.80 %** | ✓ PASS |

The solver is **correct** (it matches both the Hulme(1982) series at ka=0.05
and the true rigid-lid limit to <5 %). The **spec reference 8/9 = 0.8889 is
the defect**: no in-repo benchmark or the analytic series supports 0.8889 as
the floating-hemisphere ka→0 limit — the analytic series itself approaches
~0.831, and the repo's own rigid-lid benchmark pins 0.830954.

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **The spec "8/9" is a reference artifact.** The formula
  A33 = (8/9)·ρ·(2πa³/3) = (16/27)πρa³ is algebraically 8/9 of ρ·∇, but it is
  **not** the floating-hemisphere ka→0 limit. The correct even-mode
  (rigid-lid) value is 0.830954; the odd-mode (pressure-release) endpoint is
  0.5. The spec's "extrapolation to ka=0 gives 0.8889" is contradicted by the
  analytic Hulme series (ka=0.0001 → 0.8315).
- **The spec "A11 = 0 at ka→0" is also unsupported.** The analytic series
  gives A11(ka→0) ≈ 0.5 (0.500019 at ka=0.0001), not 0. The "no net volume
  displacement in surge" argument does not apply to the floating-hemisphere
  radiation problem.
- **m30601 config substitution is undocumented.** The m30601 case.json
  "physics" asserts "A33 → 8/9 = 0.8889 (rigid-lid limit)" while the actual
  `ref`/`tolerance` use the Hulme ka=0.05 value (0.87637). This is an
  internal inconsistency and a silent deviation from the task spec; it flips
  the ka=0.05 verdict from FAIL (5.77 % vs 8/9) to PASS (4.42 % vs 0.87637).
- **Mesh limitation**: at ka=0.2/0.5 the 1024-panel mesh is too coarse
  (10 %/28.5 % error vs Hulme) — expected for shorter wavelengths; the
  low-ka band (0.05–0.1) is the regime this anchor is meant to cover.
- **Scope**: this audit verifies the m30601 benchmark config/reference/verdict
  only; it does not re-validate the whole BEM-HULME-HEMISPHERE case pool
  (which is independently PASS at ≤1.15 % on the case mesh per its README).

## ⑥ 误差判定（关键量 vs 基准，逐项，是否 <3 %）

| key quantity | vs which baseline | rel err | <3 % ? |
|---|---|---|---|
| A33(ka=0.05) | spec 8/9 = 0.8889 | 5.77 % | ✗ (and >5 % → FAIL) |
| A33(ka=0.05) | m30601 Hulme 0.87637 | 4.42 % | ✗ (but <5 % → PASS) |
| A33(ka=0.05) | true rigid-lid 0.831 | 0.80 % | ✓ |
| A11(ka=0.05) | m30601 Hulme 0.51024 | 2.25 % | ✓ |

**Explicit answer**: the solver's A33(ka=0.05) is **not** within 3 % of the
task-spec reference (8/9) — it is 5.77 % away, i.e. outside the 5 % gate. It
**is** within 3 % of the true rigid-lid limit (0.80 %) and within 5 % of the
Hulme(1982) ka=0.05 value (4.42 %). The m30601 PASS verdict is therefore
**not reproducible against the spec** and the **spec reference must be
corrected** (to 0.831) before this anchor can be trusted. No reference value
was altered, no tolerance relaxed, and no test modified in this audit.

## Artifacts

- `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/audit.json` — machine
  verdict (FAIL), rerun_got, rel_error, ref_check, tamper_check, evidence.
- `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/{case,results,verdict,
  lowka_results}.json` — m30601 committed artefacts (unchanged, read-only).
- `benchmarks/verified/bem_rigid_lid_hemisphere*/` — in-repo independent
  source pinning the true rigid-lid limit 0.830954.
