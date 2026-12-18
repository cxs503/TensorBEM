#!/usr/bin/env python3
"""R1 independent audit for BEM-EXTERIOR-HARMONIC-ELLIPSOID (m33082).

Independence design:
  * Reference path is CLOSED-FORM only (own polynomial code below, no
    tensorbem.analytic import): psi_l = h_l / r^(2l+1),
    grad(psi_l) = grad(h_l)/r^(2l+1) - (2l+1) h_l x / r^(2l+3).
  * Object under test = repo code: ellipsoid_mesh, solve_laplace_surface_neumann,
    evaluate_surface_field (the BEM solver is what the benchmark grades).
  * Circularity guard: the in-repo solid_harmonic (used by run.py for BOTH the
    manufactured data and the reference) is cross-checked against the closed
    form at 20000 random points; any mismatch would invalidate the case.
  * The manufactured normal data q_e is computed HERE from the closed-form
    gradient (not from run.py's kelvin_field), so the solve is driven by an
    independent data path.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorbem.geometry3d import ellipsoid_mesh  # object under test
from tensorbem.solver3d import (  # object under test
    solve_laplace_surface_neumann,
    evaluate_surface_field,
)
from tensorbem.analytic import solid_harmonic  # circularity guard only

AXES = (1.5, 1.0, 0.75)
PROBES = np.array(
    [
        [0.0, 0.0, 2.5],
        [1.7677669529663687, 0.0, 1.7677669529663687],
        [2.5, 0.0, 0.0],
        [0.0, 0.0, 4.0],
    ]
)
HARMONICS = {1: "z", 2: "2z2-x2-y2", 3: "z(2z2-3x2-3y2)"}


# ---------------------------------------------------------------------------
# Closed-form reference (INDEPENDENT: no repo function)
# ---------------------------------------------------------------------------
def h_and_grad(l: int, p: np.ndarray):
    """Own evaluation of h_l and grad h_l at points p (M,3)."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if l == 1:
        return z, np.column_stack((np.zeros_like(x), np.zeros_like(x), np.ones_like(x)))
    if l == 2:
        return (
            2.0 * z**2 - x**2 - y**2,
            np.column_stack((-2.0 * x, -2.0 * y, 4.0 * z)),
        )
    if l == 3:
        return (
            2.0 * z**3 - 3.0 * x**2 * z - 3.0 * y**2 * z,
            np.column_stack((-6.0 * x * z, -6.0 * y * z, 6.0 * z**2 - 3.0 * x**2 - 3.0 * y**2)),
        )
    raise ValueError(l)


def psi_and_grad(l: int, p: np.ndarray):
    """Kelvin transform psi_l = h_l/r^(2l+1) and its gradient, closed form."""
    h, gh = h_and_grad(l, p)
    r2 = np.einsum("ij,ij->i", p, p)
    r = np.sqrt(r2)
    psi = h / r ** (2 * l + 1)
    grad = gh / r[:, None] ** (2 * l + 1) - (2 * l + 1) * h[:, None] * p / r[:, None] ** (2 * l + 3)
    return psi, grad


# ---------------------------------------------------------------------------
# 1) Closed-form reference values at the spec probes (hand-checkable)
# ---------------------------------------------------------------------------
ref_values = {}
psi_p, _ = psi_and_grad(2, PROBES)
ref_values["psi_2_probe1"] = float(psi_p[0])
ref_values["psi_2_probe2"] = float(psi_p[1])
psi_p3, _ = psi_and_grad(3, PROBES)
ref_values["psi_3_probe1"] = float(psi_p3[0])
ref_values["net_flux"] = 0.0
print("closed-form refs:", {k: repr(v) for k, v in ref_values.items()})
spec_refs = {"psi_2_probe1": 0.128, "psi_2_probe2": 0.032, "psi_3_probe1": 0.0512, "net_flux": 0.0}
for k, v in spec_refs.items():
    ok = abs(ref_values[k] - v) <= 1e-12 * max(1.0, abs(v))
    print(f"  spec ref {k}: closed_form={ref_values[k]!r} spec={v} match={ok}")

# ---------------------------------------------------------------------------
# 2) Circularity guard: in-repo solid_harmonic vs closed form
# ---------------------------------------------------------------------------
rng = np.random.default_rng(20261218)
pts = rng.uniform(-3.0, 3.0, size=(20000, 3))
pts = np.vstack([pts, PROBES])
guard = {}
for l, name in HARMONICS.items():
    vals, grads = solid_harmonic(name, pts)
    h_own, gh_own = h_and_grad(l, pts)
    dv = float(np.max(np.abs(vals - h_own)))
    dg = float(np.max(np.abs(grads - gh_own)))
    guard[name] = {"max_abs_diff_value": dv, "max_abs_diff_grad": dg}
    print(f"guard {name}: max|dvalue|={dv:.3e} max|dgrad|={dg:.3e}")

# ---------------------------------------------------------------------------
# 3) Independent BEM re-solve (closed-form data path, repo solver)
# ---------------------------------------------------------------------------
independent = {}
for l, name in HARMONICS.items():
    rows = []
    for subdiv in (1, 2, 3):
        mesh = ellipsoid_mesh(subdiv, AXES)
        c = mesh.centroids
        psi_c, grad_c = psi_and_grad(l, c)
        q_e = -np.sum(grad_c * mesh.normals, axis=1)  # closed-form data
        result = solve_laplace_surface_neumann(mesh, q_e)
        u_num = result.boundary_values

        surf_err = u_num - psi_c
        surf_rel_l2 = float(np.sqrt(np.sum(mesh.areas * surf_err**2)) / np.sqrt(np.sum(mesh.areas * psi_c**2)))

        psi_pr, _ = psi_and_grad(l, PROBES)
        field = evaluate_surface_field(mesh, result, PROBES, domain="exterior")
        pr_err = field - psi_pr
        pr_rel_l2 = float(np.sqrt(np.sum(pr_err**2)) / np.sqrt(np.sum(psi_pr**2)))

        net = float(np.sum(q_e * mesh.areas))
        scale = float(np.sum(np.abs(q_e) * mesh.areas))
        rows.append(
            {
                "subdivisions": subdiv,
                "panels": int(mesh.panel_count),
                "surface_potential_rel_l2_error": surf_rel_l2,
                "probe_field_rel_l2_error": pr_rel_l2,
                "probe_bem": [float(v) for v in field],
                "probe_exact": [float(v) for v in psi_pr],
                "net_flux": net,
                "flux_ratio": abs(net) / scale,
                "condition_number": float(result.condition_number),
            }
        )
    independent[name] = rows
    for row in rows:
        print(
            f"INDEP {name} subdiv={row['subdivisions']}: surf={row['surface_potential_rel_l2_error']:.7f} "
            f"probe={row['probe_field_rel_l2_error']:.7f} flux={row['flux_ratio']:.3e}"
        )

out = {
    "closed_form_refs": ref_values,
    "spec_ref_match": {k: abs(ref_values[k] - v) <= 1e-12 * max(1.0, abs(v)) for k, v in spec_refs.items()},
    "solid_harmonic_guard": guard,
    "independent_solve": independent,
}
out_path = Path(__file__).with_name("audit_independent.json")
out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("wrote", out_path)
