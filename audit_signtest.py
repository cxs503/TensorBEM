"""Rigorous sign-convention test for the far-field representation formula.

Boundary solution matches reference with ratio +1 (BEM solve correct).
Far-field: code uses  p_s = -sl - dl .  My Green-identity derivation (exterior
domain, outward normal of exterior = -mesh_normal) gives  p_s = +sl + dl .
Test which matches the independent Hankel reference (Neumann residual = 0).
"""
import sys, math
import numpy as np
from scipy.special import jv, jvp, yv, yvp, hankel1

sys.path.insert(0, "src")
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import solve_helmholtz_diffraction, \
    assemble_helmholtz_double_layer, assemble_helmholtz_single_layer

a = 0.1; ka = 1.0; k = ka / a
PANELS = 256; PNODES = 12
ANGLES = np.array([0.0, math.pi/2, math.pi]); R_FAR = 10*a

def A(n): return (-1j**n)*jvp(n,ka)/(jvp(n,ka)+1j*yvp(n,ka))
def H(n,kr): return jv(n,kr)+1j*yv(n,kr)
def ref(theta):
    s = A(0)*H(0,k*R_FAR)
    for n in range(1,60): s += 2*A(n)*H(n,k*R_FAR)*math.cos(n*theta)
    return s

mesh = regular_polygon(PANELS, a)
res = solve_helmholtz_diffraction(mesh, k, incident_angle=0.0, panel_nodes=PNODES, chief_points="auto")
scattered = res.scattered_potential
targets = np.column_stack((R_FAR*np.cos(ANGLES), R_FAR*np.sin(ANGLES)))

h_far = assemble_helmholtz_double_layer(mesh, k, targets=targets, panel_nodes=PNODES)
s_far = assemble_helmholtz_single_layer(mesh, k, targets=targets, panel_nodes=PNODES)
dphiI_dn = 1j*k*(mesh.normals@np.array([1.0,0.0]))*np.exp(1j*k*(mesh.centers@np.array([1.0,0.0])))

sl = s_far @ dphiI_dn
dl = h_far @ scattered
ps_minus = -sl - dl   # code's formula
ps_plus  =  sl + dl   # my derived formula

print(f"{'theta':>8} | {'|ref|':>10} | {'|-sl-dl|':>10} | {'|+sl+dl|':>10} | "
      f"{'(-sl-dl)/ref':>14} | {'(+sl+dl)/ref':>14}")
print("-"*80)
for th, rm, rp in zip(ANGLES, ps_minus, ps_plus):
    r = ref(th)
    print(f"{th:8.4f} | {abs(r):10.6f} | {abs(rm):10.6f} | {abs(rp):10.6f} | "
          f"{rm/r:14.5f} | {rp/r:14.5f}")
print("-"*80)
print("CONCLUSION: which formula reproduces the independent reference (ratio ~ +1)?")
