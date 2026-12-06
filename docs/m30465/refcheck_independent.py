"""INDEPENDENT reference derivation for BEM-SPHERE-SHELL-ELEC.

Derives V(r), C, E_r(a) for the concentric spherical capacitor from the
two-point BVP on Laplace's equation, WITHOUT importing run.py.
  V(r) = A + B/r,  V(a)=V0, V(b)=0.
Cross-checks the case.json reference values.
"""
import json, math

a, b, V0 = 1.0, 2.0, 1.0
eps0 = 8.8541878128e-12

# --- Solve the two-point BVP symbolically (linear 2x2) ---
# A + B/a = V0 ;  A + B/b = 0
# From eq2: A = -B/b.  Sub into eq1: B*(1/a - 1/b) = V0
B = V0 / (1.0/a - 1.0/b)          # = V0*a*b/(b-a)
A = -B / b                          # = -V0*a/(b-a)
def V(r): return A + B/r

# --- Quantity 1: mid-gap potential at r=1.5 ---
r_mid = 1.5
V_mid = V(r_mid)
# closed form from spec: V0*a*(b/r - 1)/(b-a)
V_mid_cf = V0*a*(b/r_mid - 1.0)/(b-a)

# --- Quantity 2: capacitance C = Q/V0, Q = eps0 * E_r(a) * 4*pi*a^2 ---
# E_r(r) = -dV/dr = B/r^2
def Er(r): return B/r**2
Q = eps0 * Er(a) * 4.0*math.pi*a*a
C = Q / V0
C_cf = 4.0*math.pi*eps0*a*b/(b-a)   # spec closed form

# --- Quantity 3: field at inner surface ---
E_a = Er(a)
E_a_cf = V0*a*b/(a*a*(b-a))         # spec closed form

# --- Boundary pins sanity ---
assert abs(V(a) - V0) < 1e-14, "inner pin"
assert abs(V(b) - 0.0) < 1e-14, "outer pin"

# --- Compare to case.json refs ---
case = json.load(open("benchmarks/BEM-SPHERE-SHELL-ELEC/case.json"))
refs = {r["quantity"]: r["value"] for r in case["ref"]}
out = {
  "derived": {"V_mid": V_mid, "C": C, "E_r_a": E_a},
  "closed_form": {"V_mid": V_mid_cf, "C": C_cf, "E_r_a": E_a_cf},
  "case_json_ref": refs,
  "derived_vs_closedform_rel": {
     "V_mid": abs(V_mid-V_mid_cf)/abs(V_mid_cf),
     "C": abs(C-C_cf)/abs(C_cf),
     "E_r_a": abs(E_a-E_a_cf)/abs(E_a_cf)},
  "derived_vs_casejson_rel": {
     "V_mid": abs(V_mid-refs["V(r=1.5 m) (mid-gap potential)"])/abs(refs["V(r=1.5 m) (mid-gap potential)"]),
     "C": abs(C-refs["C (shell capacitance)"])/abs(refs["C (shell capacitance)"]),
     "E_r_a": abs(E_a-refs["E_r(r=a) (field at inner surface)"])/abs(refs["E_r(r=a) (field at inner surface)"])},
  "boundary_pins": {"V(a)": V(a), "V(b)": V(b)},
}
print(json.dumps(out, indent=2))
