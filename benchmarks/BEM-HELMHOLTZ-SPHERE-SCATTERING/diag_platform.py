#!/usr/bin/env python3
"""Platform diagnostic: localize x86 vs loong64 discrepancy in the
Helmholtz BEM sphere case (ka=0.5, 1280 panels). Prints environment,
quadrature-rule provenance, matrix fingerprints and solution fingerprints."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import scipy
print(f"python={sys.version.split()[0]} numpy={np.__version__} scipy={scipy.__version__}")

from tensorbem import acoustic3d as ac
from tensorbem import kernels3d as k3
from tensorbem.geometry3d import icosphere

# --- quadrature provenance ---
import numpy.polynomial.legendre as _leg
try:
    x64, w64 = _leg.leggauss(64)
    print(f"numpy leggauss(64): OK, x[0]={x64[0]!r} w[0]={w64[0]!r}")
    used64 = "numpy"
except np.linalg.LinAlgError:
    print("numpy leggauss(64): LinAlgError -> fallback")
    used64 = "fallback"
x8, w8 = k3.leggauss(8)
xn, wn = k3._legendre_newton(8)
print(f"k3.leggauss(8) x[0]={x8[0]!r} w[0]={w8[0]!r}; newton x[0]={xn[0]!r} w[0]={wn[0]!r}; "
      f"max|dx|={np.max(np.abs(x8-xn)):.3e} max|dw|={np.max(np.abs(w8-wn)):.3e}")

# --- mini case ---
mesh = icosphere(3, 1.0)
k = 0.5
sol = ac.solve_rigid_scattering(mesh, k, np.array([1.0, 0.0, 0.0]), diagnostics=True)
print(f"cond_1norm={sol.condition_number:.6e} boundary_res={sol.boundary_relative_residual:.3e} "
      f"chief_res={sol.chief_relative_residual:.3e}")
print("phi[:5] =", np.array2string(sol.phi[:5], precision=10))
print("q[:5]  =", np.array2string(sol.normal_velocity[:5], precision=10))

layers = ac.assemble_helmholtz_layer_matrices(mesh, k)
S, D = layers.single_layer, layers.double_layer
print("S[0,0] =", f"{S[0,0]!r}")
print("S[0,1] =", f"{S[0,1]!r}")
print("S[100,50] =", f"{S[100,50]!r}")
print("D[0,1] =", f"{D[0,1]!r}")
print("D[100,50] =", f"{D[100,50]!r}")
print("rowsum S (first 3) =", np.array2string(S[:3].sum(axis=1), precision=10))
print("rowsum D (first 3) =", np.array2string(D[:3].sum(axis=1), precision=10))

# far field with own quadrature
sys.path.insert(0, str(HERE))
import run
sigma = run.far_field_sigma(mesh, k, sol.phi, sol.normal_velocity, 128, 128)
print(f"sigma/pi = {sigma/np.pi:.10f}")

# direct solve of the square system (no CHIEF) for comparison
matrix = 0.5 * np.eye(S.shape[0], dtype=np.complex128) - D
rhs = -(S @ sol.normal_velocity)
phi_direct = np.linalg.solve(matrix, rhs)
print("phi_direct[:5] =", np.array2string(phi_direct[:5], precision=10))
print(f"max|phi_lstsq - phi_direct| = {np.max(np.abs(sol.phi - phi_direct)):.3e}")
sigma_direct = run.far_field_sigma(mesh, k, phi_direct, sol.normal_velocity, 128, 128)
print(f"sigma_direct/pi = {sigma_direct/np.pi:.10f}")
