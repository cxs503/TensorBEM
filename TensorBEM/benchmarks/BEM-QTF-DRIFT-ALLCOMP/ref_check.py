#!/usr/bin/env python3
"""Step-0 reference verification for BEM-QTF-DRIFT-ALLCOMP (m35693).

Checks the closed-form reference (tensorbem.cylinder_qtf.closed_form_cylinder_qtf)
against independent anchors BEFORE running the benchmark:

  R1  case.json reference values reproduce at run time (zero-hand-copy check).
  R2  Long-wave limit: T_xx(ka,ka)/A^2 -> (5*pi^2/16) * rho * g * a * (ka)^3
      (Pinsky 1980 JFM 97:177-192; repo docs dev_report_m7374_cylinder_drift_asymptotic.md).
  R3  Diagonal consistency: closed-form diagonal == near_field_cylinder_drift
      (documented regression pin in cylinder_qtf.py docstring).
  R4  m_max convergence: truncation of the MacCamy-Fuchs series.
  R5  n_theta convergence: exact periodic trapezoid (512 vs 1024).
  R6  Symmetry: T(i,j) == conj(T(j,i)).

Run:  PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-QTF-DRIFT-ALLCOMP/ref_check.py
Writes ref_check.json next to this file.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from tensorbem.cylinder_drift import near_field_cylinder_drift
from tensorbem.cylinder_qtf import closed_form_cylinder_qtf, pair_integrals

RHO, G, A = 1025.0, 9.80665, 1.0
KAS = [0.5, 0.55, 0.6]
CASE = json.load(open(HERE / "case.json"))

out = {}

# R1: reproduce case.json reference values
ref = closed_form_cylinder_qtf(KAS, radius=A, density=RHO, gravity=G, n_theta=512, m_max=14)
case_vals = {
    "T_xx(0.5, 0.5)": CASE["ref"][0]["value"],
    "T_xx(0.5, 0.55)": CASE["ref"][1]["value"],
    "T_xx(0.55, 0.55)": CASE["ref"][2]["value"],
}
got = {
    "T_xx(0.5, 0.5)": ref.matrix[0, 0].real,
    "T_xx(0.5, 0.55)": ref.matrix[0, 1].real,
    "T_xx(0.55, 0.55)": ref.matrix[1, 1].real,
}
r1 = {k: {"case_json": case_vals[k], "recomputed": got[k],
          "rel_diff": abs(got[k] - case_vals[k]) / abs(case_vals[k])} for k in case_vals}
out["R1_case_json_reproduce"] = r1
print("R1 case.json vs recomputed:")
for k, v in r1.items():
    print(f"  {k}: case={v['case_json']:.12f} recomputed={v['recomputed']:.12f} rel_diff={v['rel_diff']:.2e}")

# R2: long-wave limit 5*pi^2/16
coef = 5.0 * math.pi**2 / 16.0
out["R2_long_wave_coef_5pi2_16"] = coef
print(f"\nR2 long-wave limit, coef 5*pi^2/16 = {coef!r} (case.json ref[3] = {CASE['ref'][3]['value']!r})")
r2 = {}
for ka in (0.02, 0.05, 0.1):
    t = pair_integrals(ka, ka, radius=A, gravity=G, n_theta=512, m_max=14).qtf_surge * RHO
    asympt = coef * RHO * G * A * ka**3
    r2[str(ka)] = {"closed_form": t, "asymptotic": asympt, "ratio": t / asympt}
    print(f"  ka={ka}: T={t:.6e}  asympt={asympt:.6e}  ratio={t/asympt:.6f}")
out["R2_long_wave"] = r2

# R3: diagonal consistency with near_field_cylinder_drift
print("\nR3 diagonal consistency (closed form vs near_field_cylinder_drift):")
r3 = {}
for i, ka in enumerate(KAS):
    nf = near_field_cylinder_drift(ka, amplitude=1.0, radius=A, density=RHO, gravity=G, n_theta=720, m_max=14)
    cf = ref.matrix[i, i].real
    r3[str(ka)] = {"closed_form": cf, "near_field": nf["mean_drift_force_x"],
                   "rel_diff": abs(cf - nf["mean_drift_force_x"]) / abs(nf["mean_drift_force_x"])}
    print(f"  ka={ka}: cf={cf:.12f} nf={nf['mean_drift_force_x']:.12f} rel_diff={r3[str(ka)]['rel_diff']:.2e}")
out["R3_diagonal_consistency"] = r3

# R4: m_max convergence
print("\nR4 m_max convergence (ka=0.6 diagonal, worst pair):")
r4 = {}
for mm in (10, 14, 20, 24):
    t = pair_integrals(0.6, 0.6, radius=A, gravity=G, n_theta=512, m_max=mm).qtf_surge * RHO
    r4[str(mm)] = t
    print(f"  m_max={mm}: T={t:.12f}")
out["R4_mmax"] = r4

# R5: n_theta convergence
print("\nR5 n_theta convergence (ka=0.5/0.55 off-diagonal):")
r5 = {}
for nt in (128, 512, 1024):
    t = pair_integrals(0.5, 0.55, radius=A, gravity=G, n_theta=nt, m_max=14).qtf_surge * RHO
    r5[str(nt)] = t
    print(f"  n_theta={nt}: T={t:.15f}")
out["R5_ntheta"] = r5

# R6: symmetry
print("\nR6 symmetry T(i,j) vs conj(T(j,i)):")
r6 = float(max(abs(ref.matrix[i, j] - np.conj(ref.matrix[j, i])) for i in range(3) for j in range(3)))
print(f"  max |T(i,j) - conj(T(j,i))| = {r6:.3e}")
out["R6_symmetry_max_abs"] = r6

json.dump(out, open(HERE / "ref_check.json", "w"), indent=2, default=float)
print(f"\nwritten {HERE / 'ref_check.json'}")
