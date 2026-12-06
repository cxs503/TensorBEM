#!/usr/bin/env python3
"""m30442: INDEPENDENT reference-value verification for BEM-SPHERE-SHELL-ELEC.

Derives the closed form from scratch (two-point BVP for V(r)=A+B/r) and
cross-checks the three graded quantities. Does NOT import run.py.
"""
import math

a, b, V0 = 1.0, 2.0, 1.0
eps0 = 8.8541878128e-12

# --- Independent derivation: V(r) = A + B/r, V(a)=V0, V(b)=0 ---
# A + B/a = V0 ; A + B/b = 0  =>  B = V0/(1/a - 1/b) = V0*a*b/(b-a)
B = V0 / (1.0/a - 1.0/b)
A = -B / b
def V(r):
    return A + B / r
print("A =", A, " B =", B)
print("check V(a) =", V(a), " (want", V0, ")")
print("check V(b) =", V(b), " (want 0)")

# closed form from case spec: V(r)=V0*a*(b/r-1)/(b-a)
def V_spec(r):
    return V0 * a * (b / r - 1.0) / (b - a)
for r in (a, 1.25, 1.5, 1.75, b):
    print(f"r={r}: derived={V(r):.12f}  spec={V_spec(r):.12f}  match={abs(V(r)-V_spec(r))<1e-12}")

# --- Graded quantities ---
V_mid = V(1.5)
# Capacitance: Q = eps0 * E(a) * 4*pi*a^2 ; E(r) = -dV/dr = B/r^2
E_r = lambda r: B / r**2
Q = eps0 * E_r(a) * 4.0 * math.pi * a**2
C = Q / V0
C_formula = 4.0 * math.pi * eps0 * a * b / (b - a)
E_a = E_r(a)
E_a_formula = V0 * a * b / (a**2 * (b - a))

print()
print("V(1.5)      =", V_mid, "  spec_ref=0.333333  rel=", abs(V_mid-0.333333)/0.333333)
print("C           =", C, "  formula=", C_formula, "  spec_ref=2.2253e-10  rel=", abs(C-2.2253e-10)/2.2253e-10)
print("E_r(a)      =", E_a, "  formula=", E_a_formula, "  spec_ref=2.0  rel=", abs(E_a-2.0)/2.0)
print()
print("normalized C (eps=1):", 4.0*math.pi*a*b/(b-a), " (spec says 25.132741)")
