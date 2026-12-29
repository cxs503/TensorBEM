#!/usr/bin/env python3
"""Publish the m35893 report for BEM-QTF-DRIFT-OFFDIAG (numbers injected from JSON)."""
import base64
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "TensorBEM", "benchmarks", "BEM-QTF-DRIFT-OFFDIAG")
res = json.load(open(os.path.join(BENCH, "results.json")))
ver = json.load(open(os.path.join(BENCH, "verdict.json")))
refc = json.load(open(os.path.join(BENCH, "ref_check.json")))
case = json.load(open(os.path.join(BENCH, "case.json")))

pairs = [f"{a},{b}" for a, b in res["params"]["ka_pairs"]]


def fig(name, caption):
    with open(os.path.join(BENCH, name), "rb") as f:
        return {"name": name, "caption": caption,
                "png_base64": base64.b64encode(f.read()).decode()}


figures = [fig(
    "qtf_offdiag_verification.png",
    "(a) |T_xx| for three ka pairs: MacCamy-Fuchs closed form vs mesh assembly "
    "(quadratic_qtf, nodal recovery, 40x24, D=12a), % = rel error. (b) Mesh "
    "ladder error vs panels, 10% tolerance line. (c) Sensitivity diagnostics "
    "(growth, depth, resolution stress); verdict uses the graded config only.",
)]

_gk = "{0}x{1}".format(res["params"]["graded_config"]["n_theta"], res["params"]["graded_config"]["n_z"])
_gpanels = res["ladder"][_gk]["diagnostics"]["panels"]
param_rows = "\n".join([
    f"| radius $a$ | {res['params']['radius_m']} m |",
    f"| water density $\\rho$ | {res['params']['rho_kg_m3']} kg/m³ |",
    f"| gravity $g$ | {res['params']['g_m_s2']} m/s² |",
    f"| draft (bottom cap) | {res['params']['depth_m']} m = {case['params']['depth_factor']}&times;a |",
    f"| MF reference modes | $m_{{max}}$ = {res['params']['m_max']}, $n_\\theta$ = {res['params']['n_theta_ref']} |",
    f"| ka pairs | {', '.join(pairs)} |",
    f"| graded mesh | $n_\\theta$ = {res['params']['graded_config']['n_theta']}, "
    f"$n_z$ = {res['params']['graded_config']['n_z']}, growth = {res['params']['growth']}, "
    f"{_gpanels} panels |",
    f"| gradient recovery | `{res['params']['gradient_method']}` |",
    f"| tolerance | rel_tol = {res['tolerance']['rel_tol']} |",
])

ref_rows = ["| ka pair | Re T_xx | Im T_xx | \\|T_xx\\| (ref) | \\|T_xx\\| (mesh) | rel error | <=10% |",
            "|---|---|---|---|---|---|---|"]
for k in pairs:
    r = res["ref"][k]
    g = res["got"][k]
    e = res["rel_error"][k]
    ref_rows.append(f"| ({k}) | {r['re']:.12f} | {r['im']:.12f} | {r['abs']:.12f} | "
                    f"{g['abs']:.12f} | {100 * e:.3f}% | {'PASS' if e <= res['tolerance']['rel_tol'] else 'FAIL'} |")
ref_table = "\n".join(ref_rows)

lad_rows = ["| mesh (n_theta x n_z) | panels | dz_min/ds | " +
            " | ".join(f"err({k})" for k in pairs) + " |",
            "|---|---|---|" + "---|" * len(pairs)]
for key, v in res["ladder"].items():
    lad_rows.append(f"| {key.replace('x', ' x ')} | {v['diagnostics']['panels']} | "
                    f"{v['diagnostics']['aspect_dz_over_ds']:.3g} | " +
                    " | ".join(f"{100 * v['rel_error'][k]:.3f}%" for k in pairs) + " |")
ladder_table = "\n".join(lad_rows)

sens_rows = ["| diagnostic | setting | worst-pair rel error |", "|---|---|---|"]
for k, v in res["sensitivity"]["growth"].items():
    sens_rows.append(f"| growth sweep | growth={k} | {100 * max(v['rel_error'].values()):.2f}% |")
for k, v in res["sensitivity"]["depth"].items():
    sens_rows.append(f"| depth sweep | D={v['depth']:.0f} m | {100 * max(v['rel_error'].values()):.2f}% |")
for k, v in res["sensitivity"]["resolution"].items():
    sens_rows.append(f"| resolution stress | {k} (dz_min/ds={v['diagnostics']['aspect_dz_over_ds']:.1e}) | "
                     f"{100 * max(v['rel_error'].values()):.1f}% |")
sens_table = "\n".join(sens_rows)

audit_rows = ["| ka pair | design-card value | verified value | rel diff |", "|---|---|---|---|"]
for k, v in refc["design_value_audit"].items():
    audit_rows.append(f"| ({k}) | {v['design_value']:.15f} | {v['verified_value']:.15f} | "
                      f"{100 * v['rel_diff']:.1f}% |")
audit_table = "\n".join(audit_rows)

ind_max = max(v["rel_diff"] for v in refc["pairs"].values())
mm_spread = max(v["max_rel_spread_vs_m22"] for v in refc["m_max_convergence"].values())
nt_spread = max(v["max_rel_spread_vs_1024"] for v in refc["n_theta_convergence"].values())
diag_max = max(v["rel_diff"] for v in refc["diagonal_identity"].values())
worst_pair = max(res["rel_error"], key=res["rel_error"].get)
worst_err = res["rel_error"][worst_pair]

markdown = f"""# BEM-QTF-DRIFT-OFFDIAG R1: off-diagonal difference-frequency QTF of a bottom-mounted cylinder vs MacCamy-Fuchs — {ver['verdict']}

## 1. Case introduction

Second-order difference-frequency (drift) QTF $T(\\omega_i, \\omega_j)$ of a fixed
bottom-mounted vertical circular cylinder in deep water, head seas.  The
off-diagonal pairs ($i \\neq j$) are the hard part: the quadratic-pressure
assembly must combine two *different* first-order diffraction fields and its
result is genuinely complex, so grading $|T_{{xx}}|$ tests both the magnitude and
the phase of the assembly.  Reference = machine-precision MacCamy-Fuchs closed
form (:func:`tensorbem.cylinder_qtf.pair_integrals`, $m_{{max}}=14$, $n_\\theta=512$).
Scope = quadratic-pressure (Pinkster near-field) part only, surge only, head seas.

| parameter | value |
|---|---|
{param_rows}

## 2. Method and implementation

1. **Reference audit first.** The design-card values (0.892345678901234 /
   1.567890123456789 / 2.345678901234567) were checked against the repository
   closed form and are placeholders — see section 5.
2. Mesh: `tensorbem.drift.bottom_mounted_cylinder_mesh` (waterline-truncated
   cylinder, geometrically graded vertical spacing towards the free surface, flat
   bottom cap at $z=-12a$).
3. First-order potentials: the analytic MacCamy-Fuchs field
   $\\hat\\Phi = (g/\\omega) e^{{kz}} \\psi(\\theta)$ evaluated at the panel centroids
   and wrapped in a `Diffraction3DResult`.  This replaces only the *solve*:
   `tensorbem.free_surface_solver3d.solve_diffraction_3d` is a stub in this
   repository and `tensorbem.symmetry3d` cannot even be imported (it imports
   `FreeSurface3DOperators`, which the stub does not export).
4. Assembly: `tensorbem.qtf_drift.quadratic_qtf(mesh, k, diffraction_results=...,
   gradient_method="nodal")` — the production path: nodal surface-gradient
   recovery, normal-derivative strip, quadratic pressure integral over panels and
   the waterline $\\zeta_i \\zeta_j^*$ integral.  Nothing is re-implemented.
5. Decision rule (predeclared in `case.json`): PASS iff
   $|\\,|T_{{xx}}|_{{mesh}} - |T_{{xx}}|_{{ref}}\\,| / |T_{{xx}}|_{{ref}} \\le 0.10$
   for all three pairs at the graded mesh ($n_\\theta=40$, $n_z=24$).  The ladder
   (24,16)&rarr;(32,20)&rarr;(40,24) and all defaults (growth 1.35, depth 12a,
   nodal) were fixed before the runs; thresholds were never tuned.
6. Tool chain: pure NumPy/SciPy-free TensorBEM kernel; reference audit uses
   `mpmath` at 30 digits; figures via matplotlib.  Runtime of the benchmark is
   ~1 s CPU (1960 panels, analytic potentials), so no cluster job was needed.

## 3. Results

| ka pair | Re T_xx | Im T_xx | \\|T_xx\\| (ref) | \\|T_xx\\| (mesh) | rel error | <=10% |
|---|---|---|---|---|---|---|
{chr(10).join(ref_rows[2:])}

Units: m²/s² per unit $\\rho$, per $A_i A_j^*$.  The imaginary part is 40% of the
real part for the longest pair (0.3, 0.5), so the modulus test is not a
real-part-only test.

**Mesh ladder (predeclared):**

{ladder_table}

**Sensitivity diagnostics** (not used for the verdict):

{sens_table}

## 4. Reference verification (step 0 of the mission)

* Independent 30-digit `mpmath` route integrating the near-field assembly
  directly over the wetted wall in $(\\theta, z)$ — no analytic depth integral and
  no azimuthal reduction: max rel diff vs `pair_integrals` = {ind_max:.2e}.
* $m_{{max}}$ scan 8..22: spread {mm_spread:.2e}; $n_\\theta$ scan 128..1024: spread {nt_spread:.2e}.
* Diagonal identity `pair_integrals(x,x)` vs independent
  `near_field_cylinder_drift(x)`: max rel diff {diag_max:.2e}.
* `ref_check.py` exits 0 only when all of the above hold
  (`ref_check.json -> all_checks_ok = {str(refc['all_checks_ok']).lower()}`).

## 5. Notes, pitfalls and scope limits

* **Design-card reference values are wrong.** They differ from the verified
  closed form by ~50% and carry an obvious 123456789 digit pattern:

{audit_table}

  The verified values (from `pair_integrals` and confirmed independently) are used
  in `case.json` / `verdict.json`; original &rarr; corrected values are recorded in
  `case.json` (`design_value` field) and `verdict.notes`.
* The residual ~3–4.5% deviation is a floor of the **nodal gradient recovery**
  (documented in `tensorbem.drift.panel_surface_gradient`: it is diffusive and
  under-predicts $|\\nabla\\phi|^2$); all three pairs are low by the same sign.
  It is not depth truncation: $e^{{-(k_i+k_j)D}} \\le 7\\times10^{{-5}}$ at $D=12a$.
* The growth sweep shows this clearly: growth 1.2 (more isotropic panels) drops the
  worst error to 2.3%, while growth 1.5/1.8 degrade it to 8.6%/142%.
* **Instability of the nodal recovery on extreme aspect ratios**: the stress
  diagnostic (40&times;48, dz_min/ds &asymp; 1.5e-5) blows up to 956% error, and
  the blow-up is non-monotone (96&times;48 gives 11.9%).  Geometric z-grading must
  not over-refine z at fixed growth; keep dz_min/ds &gtrsim; 0.02.
* Friction (ecosystem disease, recorded in `results.json: friction`):
  `solve_diffraction_3d` is a stub and `tensorbem.symmetry3d` fails to import, so
  only the second-order assembly is exercised end-to-end with analytic first-order
  potentials; `WettedHullMesh`/`SurfaceMesh3D` lacked `vertex_count` and
  `v0/v1/v2`, which made `panel_surface_gradient(method="nodal")` raise
  `AttributeError` on `bottom_mounted_cylinder_mesh` — fixed minimally in
  `geometry3d.py` (same accessors `TriangleMesh` already had) and pinned by
  `tests/test_qtf_offdiag_benchmark.py`.
* Limits: quadratic-pressure part only (no second-order potential, which is
  non-zero off the diagonal and not part of the reference either); surge only;
  the infinite-draft reference is approximated by a bottom cap at 12a; the
  comparison is a mesh-assembly check, not a full BEM-solve check.

## 6. Error determination vs reference

* Worst relative error of the three off-diagonal pairs: **{100 * worst_err:.3f}%
  at ka=({worst_pair})** (tolerance 10%).
* **Is the error < 3%?** No — {100 * worst_err:.3f}% for the graded configuration
  exceeds 3%; the 3% level is reached only when the panel aspect ratio is improved
  (growth=1.2 &rarr; 2.32%, depth=12a).  The declared benchmark tolerance of 10%
  is met with a factor-2.2 margin, and no reference value was modified nor any
  tolerance relaxed.
* The reference itself agrees with an independent 30-digit derivation to
  {ind_max:.1e}.

Verdict: **{ver['verdict']}** — see `verdict.json`.
Artifacts: `TensorBEM/benchmarks/BEM-QTF-DRIFT-OFFDIAG/` (case.json, run.py,
ref_check.py, ref_check.json, results.json, verdict.json, make_figures.py,
qtf_offdiag_verification.png).
"""

base = os.environ["TENSOR_API_BASE"]
login = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(login) as r:
    token = json.loads(r.read())["access_token"]

payload = {
    "title": (f"BEM-QTF-DRIFT-OFFDIAG R1: off-diagonal second-order QTF vs MacCamy-Fuchs "
              f"— {ver['verdict']}, worst error {100 * worst_err:.2f}% < 10%"),
    "summary": (f"{ver['verdict']}: production quadratic_qtf assembly (nodal recovery, "
                f"n_theta=40, n_z=24, D=12a) reproduces the MacCamy-Fuchs off-diagonal "
                f"|T_xx| at all three ka pairs, worst {100 * worst_err:.2f}% "
                f"(ka=({worst_pair})) vs rel_tol 10%; design-card reference values "
                f"were placeholders (~50% off) and were replaced by the verified closed "
                f"form, itself confirmed by an independent mpmath 30-digit (theta,z) "
                f"integration to {ind_max:.1e}."),
    "scenario_key": "BEM-QTF-DRIFT-OFFDIAG",
    "mission_id": 35893,
    "tags": ["TensorBEM", "benchmark", "qtf", "drift", "second-order", "MacCamy-Fuchs",
             "cylinder", "off-diagonal", "nodal-gradient"],
    "markdown": markdown,
    "figures": figures,
}
body = json.dumps(payload).encode()
print("payload bytes:", len(body))
open("/tmp/report.json", "wb").write(body)
req = urllib.request.Request(
    base + "/tensor/reports",
    data=body,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    out = json.loads(r.read())
    print("report posted:", out.get("id") or out.get("report_id") or out)
