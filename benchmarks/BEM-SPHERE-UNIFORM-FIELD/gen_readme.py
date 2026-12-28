#!/usr/bin/env python3
"""Generate README.md (numbers injected from results.json/case.json/spec.json,
zero hand-copy) and the two case figures for BEM-SPHERE-UNIFORM-FIELD."""
import json
import math
import sys
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
REPO_ROOT = CASE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

rows = json.loads((CASE / "results.json").read_text())
case = json.loads((CASE / "case.json").read_text())
spec = json.loads((CASE / "spec.json").read_text())

a = case["params"]["a_m"]
E0 = case["params"]["E0_V_m"]
eps = case["params"]["eps_F_m"]
ref_p = 4 * math.pi * eps * E0 * a**3
ref_s = 3 * eps * E0
tol = spec["acceptance"]["reference"]["rel_tol"]
finest = rows[-1]

# ---------------- figures ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

panels = [r["panels"] for r in rows]
err_p = [r["err_p"] for r in rows]
err_s = [r["err_sigma"] for r in rows]

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
ax.loglog(panels, err_p, "o-", label="dipole moment p")
ax.loglog(panels, err_s, "s-", label="peak charge density $\\sigma_{max}$")
ax.axhline(tol, color="red", ls="--", lw=1, label=f"rel_tol = {tol:.0%}")
ax.set_xlabel("icosphere panels (20$\\cdot$4$^n$)")
ax.set_ylabel("relative error vs l=1 closed form")
ax.set_title("BEM-SPHERE-UNIFORM-FIELD convergence ladder")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CASE / "fig_convergence.png")
plt.close(fig)

from tensorbem.geometry3d import icosphere
from tensorbem.solver3d import solve_laplace_surface

fig_panels = 1280 if finest["panels"] > 1280 else finest["panels"]
n = int(round(math.log2(fig_panels / 20) / 2))
mesh = icosphere(n, radius=a)
v, f = mesh.vertices, mesh.faces
v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
centers = (v0 + v1 + v2) / 3.0
normals = np.cross(v1 - v0, v2 - v0)
areas = 0.5 * np.linalg.norm(normals, axis=1)
res = solve_laplace_surface(mesh=mesh, boundary_values=E0 * centers[:, 2],
                            domain="exterior", quadrature_order=8)
dphi_inc_dn = -E0 * centers[:, 2] / a
sigma = -eps * (dphi_inc_dn - res.normal_derivative)
theta = np.arccos(np.clip(centers[:, 2] / a, -1, 1))

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
order = np.argsort(theta)
ax.plot(np.degrees(theta[order]), sigma[order] / (eps * E0), ".", ms=3,
        alpha=0.6, label=f"BEM ({fig_panels} panels)")
th = np.linspace(0, np.pi, 200)
ax.plot(np.degrees(th), 3 * np.cos(th), "k-", lw=1.5,
        label="analytic $3\\cos\\theta$")
ax.set_xlabel(r"$\theta$ [deg]")
ax.set_ylabel(r"$\sigma/(\varepsilon_0 E_0)$")
ax.set_title("Surface charge density, conducting sphere in uniform field")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CASE / "fig_sigma_theta.png")
plt.close(fig)

# ---------------- README ----------------
def fmt(x):
    return f"{x:.6e}"

ladder_lines = []
for r in rows:
    ladder_lines.append(
        f"| {r['panels']} | {fmt(r['p'])} | {fmt(ref_p)} | {r['err_p']:.4%} | "
        f"{'PASS' if r['pass_p'] else 'FAIL'} | {fmt(r['sigma_max'])} | "
        f"{fmt(ref_s)} | {r['err_sigma']:.4%} | "
        f"{'PASS' if r['pass_sigma_max'] else 'FAIL'} | {r.get('wall_seconds', float('nan')):.1f} |"
    )
ladder = "\n".join(ladder_lines)

ref_lines = []
for q in case["ref"]:
    ref_lines.append(f"| {q['quantity']} | {fmt(q['value'])} | {q['unit']} | {q['source']} | {q['locator']} |")
ref_table = "\n".join(ref_lines)

wall = {r["panels"]: r.get("wall_seconds", float("nan")) for r in rows}
readme = f"""# BEM-SPHERE-UNIFORM-FIELD

Conducting sphere in a uniform electric field: dipole moment / surface charge /
potential (exterior 3-D Laplace BEM vs l=1 closed form).

## Problem

{case['physics']}

The far field phi = -E0*z is imposed via the uniform-field particular solution
(phi_inc = -E0*z); the scattered potential satisfies the exterior Dirichlet
problem with boundary data phi_scat = E0*z on the sphere (conductor held at 0 V,
net charge zero). The BEM surface charge sigma = -eps*d(phi_tot)/dn is compared
against the exact l=1 (dipole) closed form.

## Parameters

| parameter | value | unit |
|---|---|---|
| sphere radius a | {a} | m |
| far-field E0 | {E0} | V/m |
| permittivity eps | {eps} | F/m |
| geometry | {case['params']['geometry']} | - |
| method | {case['params']['method']} | - |

## Reference values (l=1 closed form)

| quantity | value | unit | source | locator |
|---|---|---|---|---|
{ref_table}

## Tolerance

rel_tol = {tol} on the max relative error of {{dipole moment p, sigma_max}}
(BEM vs l=1 closed form) at the finest icosphere.

## ref vs got (convergence ladder, this run)

| panels | p (C.m) | p ref | err p | p verdict | sigma_max (C/m^2) | sigma ref | err sigma | sigma verdict | wall (s) |
|---|---|---|---|---|---|---|---|---|---|
{ladder}

Finest mesh ({finest['panels']} panels): p error {finest['err_p']:.4%},
sigma_max error {finest['err_sigma']:.4%} -> acceptance
{'PASS' if (finest['err_p'] <= tol and finest['err_sigma'] <= tol) else 'FAIL'}
(tolerance {tol:.0%}).

## Reproduce

```
{case['suggested_command']}
```

Writes `results.json` (ladder, merged by panel count) and `result.json`
(TensorBench benchmark-result.schema.json record, finest mesh) into this
directory. `--report-only` re-derives `result.json` from `results.json`
without solving (used after merging a cluster-produced 5120-panel row).

## Runtime

Local wall time of this run: 80 panels {wall.get(80, float('nan')):.1f} s,
320 panels {wall.get(320, float('nan')):.1f} s,
1280 panels {wall.get(1280, float('nan')):.1f} s
(5120 panels on the cluster, see results.json `wall_seconds`).

## Figures

- `fig_convergence.png` - relative error of p and sigma_max vs panel count
  (log-log), with the {tol:.0%} tolerance line.
- `fig_sigma_theta.png` - BEM surface charge density sigma(theta) vs the
  analytic 3*eps*E0*cos(theta) (1280-panel mesh; the 5120-panel
  row is aggregate-only in results.json).

## History / evidence

- `verdict.json` - R1 verdict (mission 32199, PASS at 1280 panels);
  `verdict_r1_m32199.json` is the byte-identical R1 record.
- `audit.json` - independent R1 recheck (mission 32287): PASS confirmed,
  reference values re-derived, tamper check clean, kernel REAL-ness verified
  (solver3d cross-validated against Capytaine/scikit-fem in
  docs/xval_laplace_sphere/REPORT.md).
- `result.json` - TensorBench schema-conformant record of the finest mesh.

## Limitations

- Flat-faceted icosphere: the sphere is approximated by planar triangles, so
  the geometry error decays only first order in panel size; the 2% tolerance
  is met at 1280 panels and the error keeps decreasing at 5120 panels.
- sigma_max is a max over panel-averaged densities; the true peak sits at the
  pole and is captured only to the panel-averaging accuracy.
- The surface-potential quantity |phi|_max = E0*a is the imposed Dirichlet
  magnitude (BC), not an independently solved field; the graded quantities are
  p and sigma_max.
- Non-blocking citation note (from audit.json): the case.json locator
  "Jackson 3rd ed., Sec 11.1" is a probable mis-locator (the standard
  conducting-sphere-in-uniform-field result is Sec 2.5); the cited values and
  formulas are correct standard electrostatics.
"""
(CASE / "README.md").write_text(readme)
print("README.md + figures written")
print("finest:", finest["panels"], "err_p", f"{finest['err_p']:.4%}",
      "err_s", f"{finest['err_sigma']:.4%}")
