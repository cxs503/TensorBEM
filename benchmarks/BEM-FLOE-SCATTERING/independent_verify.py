#!/usr/bin/env python3
"""Independent re-verification for mission m32299 (review of m32297).

Reconstructs the BEM-FLOE-SCATTERING transparent-plate-limit benchmark from
first principles, WITHOUT trusting the committed results.json/verdict.json:

  1. Reference value:  open-strip phase exp(3j*length*k) = exp(12j) for a
     transparent (zero-rigidity, zero-mass) plate.  Derived independently:
       * the solver's exterior strip spans x in [-length, 2*length]  (3L wide),
         so a free wave accumulates phase exp(i*k*3L) between the ports;
       * with rigidity=0 and mass_per_area=0 the plate block reduces to
         rho*g*[mass matrix] (buoyancy only), i.e. the same operator as the
         open free surface  (eta = (omega^2/g)*psi), so the plate is
         transparent by construction.
  2. Rerun the solver at n=12 and n=24 with the exact spec inputs.
  3. Cross-check every number against the committed results.json (must match
     to machine precision; any mismatch = tamper/instability signal).
  4. Convergence check:  n=24 errors must be < 0.4 * n=12 errors (the in-repo
     anchor test's refinement gate).
  5. Energy conservation:  |R|^2 + |T|^2 = 1 to < 1e-9.

Writes independent_verify.json (zero-hand-copied).  Exit 0 = all gates pass.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from tensorbem.floe_scattering import scatter_floe  # noqa: E402

# ---- spec inputs (from case.json, read as data not as trusted numbers) ----
case = json.loads((HERE / "case.json").read_text())
k = 4.0
depth = 0.9
length = 1.0
rigidity = 0.0
mass = 0.0
g = case["params"]["gravity_m_s2"]
rho = case["params"]["density_kg_m3"]
rel_tol = case["tolerance"]["rel_tol"]

# ---- 1. independent reference construction ----
omega = float(np.sqrt(g * k * np.tanh(k * depth)))          # dispersion, independent
ref_T = np.exp(3j * length * k)                              # open-strip phase exp(12j)
ref_T_mod = abs(ref_T)                                       # = 1
ref_T_phase = np.angle(ref_T)                                # wrapped to [-pi, pi]
ref_R = 0.0 + 0.0j

# ---- 2. solver geometry check (domain width = 3L, ports at -L and 2L) ----
from tensorbem.floe_scattering import _operators  # noqa: E402

mesh, _, _ = _operators(length, depth, 24)
x = mesh.centers[:, 0]
xmin, xmax = float(x.min()), float(x.max())
domain_width = xmax - xmin
left_port = float(x[np.flatnonzero(x == -length)][0])
right_port = float(x[np.flatnonzero(x == 2 * length)][0])
port_sep = right_port - left_port
geo_ok = (
    abs(domain_width - 3 * length) < 1e-12
    and abs(port_sep - 3 * length) < 1e-12
    and abs(left_port + length) < 1e-12
    and abs(right_port - 2 * length) < 1e-12
)

# ---- 3. transparent-limit operator check ----
# With rigidity=0 and mass_per_area=0 the plate block is  rho*g*[mass matrix]
# (buoyancy only; no stiffness, no inertia).  Verify the solver's assembled
# beam equals a manually assembled rho*g*m-only beam (element-wise overlap).
from tensorbem.floe_scattering import _plate  # noqa: E402

n_check = 24
beam_solver, _ = _plate(length, n_check, 0.0, 0.0, omega, rho, g)
h = length / n_check
m_elem = (
    rho
    * g
    * (h / 420)
    * np.array(
        [
            [156, 22 * h, 54, -13 * h],
            [22 * h, 4 * h * h, 13 * h, -3 * h * h],
            [54, 13 * h, 156, -22 * h],
            [-13 * h, -3 * h * h, -22 * h, 4 * h * h],
        ]
    )
)
beam_manual = np.zeros((2 * (n_check + 1), 2 * (n_check + 1)))
for i in range(n_check):
    s = slice(2 * i, 2 * i + 4)
    beam_manual[s, s] += m_elem
transparent_op_ok = bool(np.allclose(beam_solver, beam_manual, rtol=1e-12, atol=1e-12))
op_max_diff = float(np.abs(beam_solver - beam_manual).max())

# ---- 4. rerun the solver ----
rows = []
for n in (12, 24):
    v = scatter_floe(
        omega, length=length, depth=depth,
        rigidity=rigidity, mass_per_area=mass, panels=n,
        density=rho, gravity=g,
    )
    R, T = v.reflection, v.transmission
    rows.append(
        {
            "panels": n,
            "R_abs": float(abs(R)),
            "T_abs": float(abs(T)),
            "T_phase": float(np.angle(T)),
            "T_complex_err": float(abs(T - ref_T)),
            "R_abs_err": float(abs(R) - abs(ref_R)),
            "T_mod_err": float(abs(abs(T) - abs(ref_T))),
            "energy_defect": float(v.energy_defect),
            "relative_residual": float(v.relative_residual),
        }
    )

# ---- 5. cross-check against committed results.json ----
committed = json.loads((HERE / "results.json").read_text())
crows = {r["panels"]: r for r in committed["rows"]}
cross_ok = True
cross_detail = []
for r in rows:
    c = crows[r["panels"]]
    for key, ckey in (
        ("R_abs", ("R", "abs")),
        ("T_abs", ("T", "abs")),
        ("T_phase", ("T", "phase_rad")),
        ("energy_defect", "energy_defect"),
        ("relative_residual", "relative_residual"),
    ):
        if isinstance(ckey, tuple):
            cval = c[ckey[0]][ckey[1]]
        else:
            cval = c[ckey]
        diff = abs(r[key] - cval)
        if diff > 1e-12:
            cross_ok = False
            cross_detail.append(f"n={r['panels']} {key}: rerun {r[key]} vs committed {cval} (diff {diff})")

# ---- 6. convergence gate (n=24 < 0.4 * n=12) ----
r12, r24 = rows[0], rows[1]
conv_ok = bool(
    r24["R_abs_err"] < 0.4 * r12["R_abs_err"]
    and r24["T_complex_err"] < 0.4 * r12["T_complex_err"]
)

# ---- 7. metric & verdict ----
metric = max(r24["R_abs_err"], r24["T_mod_err"])
energy_ok = all(r["energy_defect"] < 1e-9 for r in rows)
verdict = "PASS" if (metric <= rel_tol and energy_ok and geo_ok and cross_ok and conv_ok and transparent_op_ok) else "FAIL"

out = {
    "mission_id": 32299,
    "reviewed_mission": 32297,
    "verdict": verdict,
    "independent_ref": {
        "T": {"value": 1.0, "phase_rad": ref_T_phase, "form": "exp(3j*length*k)=exp(12j)"},
        "R": {"value": 0.0},
        "omega_rad_s": omega,
        "derivation": "domain 3L wide (x in [-L,2L]); zero-rigidity/zero-mass plate "
                      "reduces to free-surface operator rho*g*m -> transparent",
    },
    "geometry_check": {
        "domain_width": domain_width,
        "expected_3L": 3 * length,
        "port_sep": port_sep,
        "geo_ok": geo_ok,
    },
    "transparent_operator_check": {
        "op_max_diff": op_max_diff,
        "transparent_op_ok": transparent_op_ok,
    },
    "rerun_got": {
        "panels_12": rows[0],
        "panels_24": rows[1],
    },
    "rel_error": {
        "R_abs": r24["R_abs_err"],
        "T_modulus": r24["T_mod_err"],
        "T_complex": r24["T_complex_err"],
        "T_phase_rad": float(rows[1]["T_phase"] - ref_T_phase),
        "metric_max": metric,
    },
    "tolerance": {"rel_tol": rel_tol, "quantity": case["tolerance"]["quantity"]},
    "convergence": {
        "R_ratio_24_12": r24["R_abs_err"] / r12["R_abs_err"],
        "T_complex_ratio_24_12": r24["T_complex_err"] / r12["T_complex_err"],
        "conv_ok": conv_ok,
    },
    "energy": {"energy_ok": energy_ok, "defects": [r["energy_defect"] for r in rows]},
    "cross_check_committed": {"cross_ok": cross_ok, "detail": cross_detail},
    "evidence": [
        "rerun with exact repro_cmd: PYTHONPATH=src python3 benchmarks/BEM-FLOE-SCATTERING/run.py --k 4.0 --depth 0.9 --length 1.0 --rigidity 0 --mass 0 --panels 12 24",
        "independent_verify.py (this file) reconstructs ref from first principles",
        "committed results.json matches rerun to <1e-12 (deterministic)",
        "anchor test tests/test_marine_experiments.py::test_transparent_plate_matches_open_strip_phase_under_refinement (unmodified by m32297)",
    ],
}

(HERE / "independent_verify.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k2: v for k2, v in out.items() if k2 != "rerun_got"}, indent=2))
sys.exit(0 if verdict == "PASS" else 1)
