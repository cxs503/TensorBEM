#!/usr/bin/env python3
"""Test single sphere capacitance with correct area computation."""

import sys
import numpy as np
from pathlib import Path

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[3]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.panel_quadratic import icosphere_quadratic, solve_laplace_dirichlet_quadratic, QuadraticSurfaceMesh

A = 1.0  # radius
EPSILON = 8.8541878128e-12  # permittivity

# Create single sphere mesh
sphere = icosphere_quadratic(2, radius=A)
n = len(sphere.vertices)

print(f"Number of nodes: {n}")
print(f"Number of faces: {len(sphere.faces)}")

# Compute element areas using isoparametric quadrature
faces = sphere.faces
node_coords = sphere.vertices

# Quadratic shape functions on reference triangle
def quadratic_shape_functions(L1, L2):
    L3 = 1.0 - L1 - L2
    return np.column_stack([
        L1 * (2.0 * L1 - 1.0),   # vertex 0
        L2 * (2.0 * L2 - 1.0),   # vertex 1
        L3 * (2.0 * L3 - 1.0),   # vertex 2
        4.0 * L1 * L2,           # edge 0-1
        4.0 * L2 * L3,           # edge 1-2
        4.0 * L3 * L1,           # edge 2-0
    ])

def quadratic_shape_gradients_ref(L1, L2):
    L3 = 1.0 - L1 - L2
    # Stack along axis=0 to get (6, Q, 2)
    grads = np.stack([
        np.column_stack([4.0 * L1 - 1.0, np.zeros_like(L1)]),                    # dN1/dL1, dN1/dL2
        np.column_stack([np.zeros_like(L1), 4.0 * L2 - 1.0]),                    # dN2
        np.column_stack([1.0 - 4.0 * L3, 1.0 - 4.0 * L3]),                       # dN3
        np.column_stack([4.0 * L2, 4.0 * L1]),                                   # dN4 = 4*L1*L2
        np.column_stack([-4.0 * L2, 4.0 * (L3 - L2)]),                           # dN5 = 4*L2*L3
        np.column_stack([4.0 * (L3 - L1), -4.0 * L1]),                           # dN6 = 4*L3*L1
    ], axis=0)
    # Transpose to get (Q, 6, 2)
    return grads.transpose(1, 0, 2)

# Get quadrature rule
nodes_1d, weights_1d = np.polynomial.legendre.leggauss(8)
u = 0.5 * (nodes_1d + 1.0)
w_u = 0.5 * weights_1d
v = 0.5 * (nodes_1d + 1.0)
w_v = 0.5 * weights_1d

L1 = np.repeat(u, 8)
L2 = np.tile(v, 8) * (1.0 - L1)
weights = np.outer(w_u, w_v).ravel() * (1.0 - L1)

areas = np.zeros(len(faces))

for i, face in enumerate(faces):
    nodes = node_coords[face]  # (6, 3)
    
    # Evaluate shape functions and gradients at quadrature points
    N = quadratic_shape_functions(L1, L2)  # (Q, 6)
    dN = quadratic_shape_gradients_ref(L1, L2)  # (Q, 6, 2)
    
    # Map to physical coordinates
    x = N @ nodes  # (Q, 3)
    
    # Compute tangent vectors
    dx_dL1 = dN[:, :, 0] @ nodes  # (Q, 6) @ (6, 3) = (Q, 3)
    dx_dL2 = dN[:, :, 1] @ nodes  # (Q, 6) @ (6, 3) = (Q, 3)
    
    # Compute area element
    cross = np.cross(dx_dL1, dx_dL2)  # (Q, 3)
    dS = np.linalg.norm(cross, axis=1)  # (Q,)
    
    # Integrate
    areas[i] = np.sum(dS * weights)

total_area = np.sum(areas)
print(f"Total area from mesh (isoparametric): {total_area:.6f}")
print(f"Expected area (4*pi*a^2): {4*np.pi*A**2:.6f}")
print(f"Area error: {abs(total_area - 4*np.pi*A**2)/(4*np.pi*A**2):.4%}")

# Compute nodal areas (each node gets 1/6 of each incident element's area)
node_areas = np.zeros(len(node_coords))
for i, face in enumerate(faces):
    for node in face:
        node_areas[node] += areas[i] / 6.0

total_nodal_area = np.sum(node_areas)
print(f"Total nodal area: {total_nodal_area:.6f}")

# Boundary condition: V=1 on the sphere
bc = np.ones(n)

# Solve
result = solve_laplace_dirichlet_quadratic(
    mesh=sphere,
    boundary_values=bc,
    quadrature_order=8,
    self_order=16
)

# Compute charge
q = result.nodal_values
Q = EPSILON * np.sum(q * node_areas)

# Expected charge for single sphere: Q = 4*pi*epsilon*a*V = 4*pi*epsilon*1*1
Q_expected = 4 * np.pi * EPSILON * A

print(f"Computed Q = {Q/EPSILON:.6f} (ref: {Q_expected/EPSILON:.6f}, err: {abs(Q-Q_expected)/Q_expected:.4%})")
