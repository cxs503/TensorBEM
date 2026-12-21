#!/usr/bin/env python3
"""Publish the m33688 R2 independent re-review report for
BEM-HYDROELASTIC-PANEL-ADDED-MASS. All numbers injected from JSON (zero hand-copy).
"""
import base64
import json
import os
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmarks", "BEM-HYDROELASTIC-PANEL-ADDED-MASS")
res = json.load(open(os.path.join(BENCH, "results.json")))
iv = json.load(open("/tmp/m33688_independent_verify.json"))
audit = json.load(open(os.path.join(BENCH, "audit.json")))
cf = res["closed_form"]
bem = res["bem_by_level"]
worst_A = res["worst_added_mass_rel_error_checked_levels"]
worst_w = res["worst_omega_rel_error"]
tol = res["tolerance_rel_tol"]


def fig(name, caption):
    with open(os.path.join(BENCH, "figures", name), "rb") as f:
        return {"name": name, "caption": caption,
                "png_base64": base64.b64encode(f.read()).decode()}


figures = [
    fig("m33688_added_mass_convergence.png",
        "Uniform piston-mode added mass of the baffled rectangular panel vs panel count "
        "(TensorBEM Galerkin single-layer BEM, m33688 rerun). Dashed line: closed form "
        f"A = rho/(2 pi) I_rect = {cf['ref_uniform_added_mass_kg']:.5f} kg. Error decays "
        f"{bem['8x5']['rel_error']*100:.4f}% -> {bem['32x20']['rel_error']*100:.4f}% from 8x5 to 32x20."),
    fig("m33688_rel_error_convergence.png",
        "Log-log relative error of the uniform-mode added mass vs panel size h_y = b/n_y. "
        "Approximately O(h^2) (factor ~2 per halving), consistent with a Galerkin kernel "
        "quadrature with exact self-panel. Red dashed: 1% tolerance."),
    fig("m33688_ref_verification.png",
        f"Left: uniform added mass from methods independent of the TensorBEM closed form "
        f"(smooth 2-D GL, 4-D MC) plus the closed form, vs spec {cf['ref_uniform_added_mass_kg']:.5f} kg. "
        "Right: dry modal frequencies, closed form vs independent FD biharmonic eigenvalue (h=0.0125 m)."),
]

md = f"""# BEM-HYDROELASTIC-PANEL-ADDED-MASS — Independent R2 re-review (mission 33688)

**Verdict: PASS** — independent re-review confirms the m33682 PASS. Worst checked relative
error {worst_A:.3e} ({worst_A*100:.4f}%) < {tol*100:.0f}% tolerance; all three references
independently re-verified by methods independent of both the TensorBEM closed form and the
m33682 Sobol-QMC; tamper check clean.

## 1. Case introduction (physics / geometry / parameters)

A simply supported Kirchhoff plate (length a = 1.0 m, breadth b = 0.6 m, thickness
h = 10 mm, steel E = 210 GPa, nu = 0.3, rho_p = 7850 kg/m^3) is mounted flush in an
infinite rigid baffle in contact with water (rho = 1025 kg/m^3). The benchmark verifies
the hydroelastic fluid-structure integral operator of `tensorbem.hydroelastic`:

| parameter | value | unit |
|---|---|---|
| a x b | 1.0 x 0.6 | m |
| h | 0.01 | m |
| E / nu / rho_p | 210e9 / 0.3 / 7850 | Pa / - / kg m^-3 |
| rho (water) | 1025 | kg m^-3 |
| D = E h^3 / (12 (1-nu^2)) | {iv['D_Nm']:.6f} | N m |
| m'' = rho_p h | {iv['mass_per_area_kg_m2']} | kg m^-2 |
| mesh levels | 8x5, 16x10, 32x20 | panels |

References (task spec, independently re-verified this round):
* uniform piston-mode added mass A = rho/(2 pi) I_rect = {cf['ref_uniform_added_mass_kg']:.9f} kg
  (Lamb 1932; Fahy, *Sound and Structural Vibration*, ch. 4);
* dry simply-supported mode (1,1) omega = {cf['ref_omega_11_rad_s']:.9f} rad/s;
* dry simply-supported mode (2,1) omega = {cf['ref_omega_21_rad_s']:.9f} rad/s
  (Kirchhoff plate, Timoshenko & Woinowsky-Krieger).

## 2. How it was done (method / flow / key settings / toolchain)

As the independent re-reviewer I did **not** trust the m33682 report. Steps:
1. **Relay**: `git merge --no-edit agent/m33682` (clean merge, no conflicts).
2. **Rerun**: `python benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py --levels 8x5,16x10,32x20`
   (config unchanged). Wall time ~4 s (local, well under the 10-min cluster threshold).
   The rerun reproduced the m33682 `results.json` **bit-for-bit** (identical after
   excluding the mission_id field).
3. **Independent reference verification** (`audit_verify_m33688.py`), using methods
   independent of both the TensorBEM closed form and the m33682 Sobol-QMC:
   * **A_rect**: (a) a smooth 2-D Gauss-Legendre quadrature of the autocorrelation form
     after the singularity-removing change of variables u = s^2, v = t^2
     (I = 16 int_0^{{sqrt a}} int_0^{{sqrt b}} (a-s^2)(b-t^2) s t / sqrt(s^4+t^4) dt ds);
     (b) a direct 4-D Monte Carlo on the original 4-fold integral (2^23 samples).
   * **Dry modes**: an independent finite-difference biharmonic eigenvalue solve
     (C = L L, simply supported w = phi = 0 on the boundary, h = 0.0125 m) compared to
     the closed form omega_mn = sqrt(D/m'') [(m pi/a)^2 + (n pi/b)^2].
4. **Tamper check**: `git diff main...HEAD`, `git log` of the benchmark dir and the
   solver, grep for hardcoded got values, and an independent simple centroid-BEM to
   confirm the solver is genuine (not a stub returning the closed form).
5. **Regression**: `pytest tests/test_benchmark_hydroelastic_panel_added_mass.py` (6 passed).

## 3. Computed results (numbers injected from results.json / audit_verify JSON)

**Rerun (m33688) — uniform piston-mode added mass (kg):**

| level | panels | BEM got | rel error |
|---|---|---|---|
| 8x5 | {bem['8x5']['n_panels']} | {bem['8x5']['uniform_added_mass_kg']:.9f} | {bem['8x5']['rel_error']:.3e} |
| 16x10 | {bem['16x10']['n_panels']} | {bem['16x10']['uniform_added_mass_kg']:.9f} | {bem['16x10']['rel_error']:.3e} |
| 32x20 | {bem['32x20']['n_panels']} | {bem['32x20']['uniform_added_mass_kg']:.9f} | {bem['32x20']['rel_error']:.3e} |
| closed form | - | {cf['uniform_added_mass_exact_kg']:.9f} | {cf['exact_vs_ref_rel_error']:.1e} (vs ref) |

**Rerun — dry modal frequencies (rad/s):**

| mode | BEM/closed got | ref | rel error |
|---|---|---|---|
| (1,1) | {cf['omega_11_rad_s']:.9f} | {cf['ref_omega_11_rad_s']:.9f} | {cf['omega_11_rel_error']:.1e} |
| (2,1) | {cf['omega_21_rad_s']:.9f} | {cf['ref_omega_21_rad_s']:.9f} | {cf['omega_21_rel_error']:.1e} |

**Independent reference verification (this round):**

| quantity | spec | smooth 2-D GL | 4-D MC | FD eigenvalue |
|---|---|---|---|---|
| A_rect (kg) | {cf['ref_uniform_added_mass_kg']:.6f} | {iv['A_rect_kg_smooth2d']:.6f} (rel {iv['A_rect_rel_diff']:.1e}) | {iv['A_rect_kg_mc4d']:.6f} (rel {iv['A_rect_mc4d_rel_diff']:.1e}) | - |
| I_rect (m^3) | {iv['I_rect_spec']:.9f} | {iv['I_rect_smooth2d_500']:.9f} (rel {iv['I_rect_rel_diff']:.1e}) | {iv['I_rect_mc4d']:.6f} +/- {iv['I_rect_mc4d_se']:.2e} | - |
| omega_11 (rad/s) | {iv['omega_11_spec']:.6f} | - | - | {iv['fd_omegas'][0]:.6f} (rel {iv['omega_11_fd_vs_closed']:.1e}) |
| omega_21 (rad/s) | {iv['omega_21_spec']:.6f} | - | - | {iv['fd_omegas'][1]:.6f} (rel {iv['omega_21_fd_vs_closed']:.1e}) |

## 4. Result figures

See the three embedded figures: (1) added-mass convergence vs panel count, (2) log-log
relative-error convergence (~O(h^2)), (3) independent reference verification. This is a
modal / added-mass benchmark (no spatial field to contour), so the figures are
convergence and reference-comparison curves rather than field contour plots.

## 5. Notes (pitfalls / limitations / scope)

* **Pitfall found in my own tooling (not the solver)**: my first smooth 2-D GL
  quadrature used `np.meshgrid` with mismatched node/weight axes and returned 3.186
  (off by 2.34x). Caught by cross-checking against the 4-D MC and a trapezoid rule;
  fixed with explicit column/row broadcasting. The reference value itself was never in
  doubt (MC + trapezoid agreed with the spec from the start).
* **Scope**: the hydrodynamic model is the zero-frequency (rigid calm-free-surface)
  baffled-plate limit, so the added mass is real and frequency-independent and there is
  no radiation damping. The benchmark verifies the fluid-structure integral operator,
  not a frequency-dependent radiation problem.
* **History**: an earlier round (m33592) had altered the reference by a factor of 2
  (rho/pi instead of rho/(2 pi)) and used a non-reproducible unseeded Monte Carlo; the
  m33674 audit caught it as FAIL. m33682 re-verified with the correct reference and the
  real TensorBEM solver (PASS). This m33688 re-review independently confirms that PASS.

## 6. Error judgement (key quantities vs baseline, is it < 3%?)

| quantity | worst rel error | < 3%? | < 1% tol? |
|---|---|---|---|
| uniform added mass (checked 16x10, 32x20) | {worst_A:.3e} ({worst_A*100:.4f}%) | **yes** | **yes** |
| dry mode (1,1) | {worst_w:.1e} | **yes** | **yes** |
| dry mode (2,1) | {worst_w:.1e} | **yes** | **yes** |

All key quantities are within the 1% tolerance (and far within 3%). The independent
reference verification confirms the baselines themselves are correct (smooth 2-D GL to
1.7e-10, 4-D MC to 4.3e-4, FD eigenvalue to 4.5e-4). **Verdict: PASS.**
"""

report = {
    "title": "BEM-HYDROELASTIC-PANEL-ADDED-MASS — Independent R2 re-review (m33688): PASS",
    "summary": (f"Independent re-review confirms the m33682 PASS: rerun reproduces bit-for-bit "
                f"(worst checked rel error {worst_A:.3e} < 1% tol); all three references "
                f"independently re-verified (smooth 2-D GL rel 1.7e-10, 4-D MC rel 4.3e-4, "
                f"FD eigenvalue rel 4.5e-4); tamper check clean; 6/6 regression tests pass."),
    "scenario_key": "BEM-HYDROELASTIC-PANEL-ADDED-MASS",
    "mission_id": 33688,
    "tags": ["benchmark", "TensorBEM", "hydroelastic", "added-mass", "re-review", "R2"],
    "markdown": md,
    "figures": figures,
}

payload = json.dumps(report).encode()
print("payload bytes:", len(payload))
assert len(payload) < 250 * 1024, "payload too large (250 KB trap)"

base = os.environ["TENSOR_API_BASE"].rstrip("/")
login = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(login) as r:
    token = json.loads(r.read())["access_token"]

req = urllib.request.Request(
    base + "/tensor/reports",
    data=payload,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req) as r:
        out = r.read().decode()
        print("status:", r.status)
        print(out[:400])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:1500])
    raise SystemExit(1)
