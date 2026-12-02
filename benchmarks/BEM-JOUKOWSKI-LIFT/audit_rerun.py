#!/usr/bin/env python3
"""Independent R1 audit re-run for BEM-JOUKOWSKI-LIFT (mission m29060).

Independence from the previous round (m28944 run.py):
- Closed-form C_L is recomputed from first principles here:
    circle radius a in uniform flow U at AoA alpha, Kutta condition at TE
    => Gamma = 4*pi*a*U*sin(alpha)   (Kutta 1902 / Joukowski 1909)
    C_L = 2*Gamma/(U*c)
  The chord c is taken from the code's own geometry (foil.chord), NOT
  hard-coded, and cross-checked against the spec value 4.033333.
- The BEM solve is invoked directly (same solver, same config:
  256 panels, vortex_fraction=0.25) and compared against the SPEC
  reference values, not against run.py's REF_VALUES dict.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "TensorBEM" / "TensorBEM" / "src"))

from tensorbem.lifting import JoukowskiAirfoil, solve_lifting_flow

THICKNESS = 0.1
RADIUS = 1.0
U = 1.0
SPEC_REF = {2.0: 0.23921455, 4.0: 0.47813766, 6.0: 0.71647822}
SPEC_C = 4.033333
TOL = 0.02
PANELS = 256

foil0 = JoukowskiAirfoil(thickness=THICKNESS, transform_radius=RADIUS, alpha_deg=2.0)
c = None
for attr in ("chord", "chord_length"):
    v = getattr(foil0, attr, None)
    if callable(v):
        v = v()
    if v is not None:
        c = float(v)
        break
assert c is not None, "could not find chord on JoukowskiAirfoil"

a = RADIUS + THICKNESS  # circle radius per spec: transform_radius + thickness = 1.1

out = {"chord_code": c, "chord_spec": SPEC_C, "chord_match": abs(c - SPEC_C) < 1e-4, "cases": {}}
for alpha in (2.0, 4.0, 6.0):
    gamma = 4.0 * math.pi * a * U * math.sin(math.radians(alpha))
    cl_fp = 2.0 * gamma / (U * c)  # first-principles closed form
    foil = JoukowskiAirfoil(thickness=THICKNESS, transform_radius=RADIUS, alpha_deg=alpha)
    cl_code = float(foil.exact_lift_coefficient(U))
    res = solve_lifting_flow(foil, PANELS, vortex_fraction=0.25)
    cl_bem = float(res.lift_coefficient_from_circulation)
    spec = SPEC_REF[alpha]
    out["cases"][str(alpha)] = {
        "a": a,
        "gamma_fp": gamma,
        "cl_first_principles": cl_fp,
        "cl_code_closed_form": cl_code,
        "cl_bem_256": cl_bem,
        "spec_ref": spec,
        "rel_err_bem_vs_spec": abs(cl_bem - spec) / spec,
        "rel_err_fp_vs_spec": abs(cl_fp - spec) / spec,
        "rel_err_code_vs_spec": abs(cl_code - spec) / spec,
        "pass_bem_vs_spec": abs(cl_bem - spec) / spec <= TOL,
    }
    print(json.dumps(out["cases"][str(alpha)], indent=2))

Path(__file__).with_name("audit_rerun.json").write_text(json.dumps(out, indent=2) + "\n")
print("WROTE audit_rerun.json")
