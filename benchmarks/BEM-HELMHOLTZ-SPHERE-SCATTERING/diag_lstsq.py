#!/usr/bin/env python3
"""Pinpoint the loong64 lstsq defect: solve the CHIEF-augmented system four ways
and compare residuals. ka=0.5, 1280 panels."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import scipy
import scipy.linalg
print(f"numpy={np.__version__} scipy={scipy.__version__}")

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

mesh = icosphere(3, 1.0)
k = 0.5
q = -1j * k * (mesh.normals @ np.array([1.0, 0.0, 0.0])) * np.exp(
    1j * k * (mesh.centroids @ np.array([1.0, 0.0, 0.0]))
)
layers = ac.assemble_helmholtz_layer_matrices(mesh, k)
matrix = 0.5 * np.eye(layers.panel_count, dtype=np.complex128) - layers.double_layer
rhs = -(layers.single_layer @ q)
chief_pts = ac.interior_chief_points(mesh, 5)
interior = ac.assemble_helmholtz_layer_matrices(mesh, k, targets=chief_pts)
A = np.vstack([matrix, interior.double_layer])
b = np.concatenate([rhs, interior.single_layer @ q])
print(f"system: {A.shape[0]}x{A.shape[1]}")

sols = {}
sols["np.linalg.lstsq"] = np.linalg.lstsq(A, b, rcond=None)[0]
sols["scipy.linalg.lstsq"] = scipy.linalg.lstsq(A, b)[0]
AH = A.conj().T
sols["normal-eq solve"] = np.linalg.solve(AH @ A, AH @ b)
U, s, Vh = np.linalg.svd(A, full_matrices=False)
sols["svd pinv"] = (Vh.conj().T @ (np.where(s > s[0] * 1e-12, 1.0 / s, 0.0) * (U.conj().T @ b)))

ref = sols["normal-eq solve"]
for name, x in sols.items():
    res = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    dev = np.linalg.norm(x - ref) / np.linalg.norm(ref)
    print(f"{name:22s} rel_res={res:.6e}  dev_vs_normaleq={dev:.6e}")
