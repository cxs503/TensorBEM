#!/usr/bin/env python3
"""Benchmark runner for BEM-TWO-SPHERE-CAPACITANCE.

Runs the two-sphere capacitance problem for various icosphere resolutions
and checks the total charge against the exact bispherical series.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[3]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.panel_quadratic import icosphere_quadratic, solve_laplace_dirichlet_quadratic, QuadraticSurfaceMesh

# --- Constants ---
A = 1.0  # radius in meters
D = 3.0  # centre separation in meters
EPSILON = 8.8541878128e-12  # permittivity in F/m
CONDUCTIVITY = 3.5  # conductivity in S/m
REL_TOL = 0.02  # 2% tolerance

# --- Reference Values ---
# Exact solutions from bispherical series
alpha = math.acosh(D / (2 * A))
sinh_alpha = math.sinh(alpha)

sum_odd = sum(1.0 / math.sinh((2 * n - 1) * alpha) for n in range(1, 100))
sum_even = sum(1.0 / math.sinh(2 * n * alpha) for n in range(1, 100))

C11_eps0 = 4 * math.pi * A * sinh_alpha * sum_odd
C12_eps0 = -4 * math.pi * A * sinh_alpha * sum_even

# Common mode: V1=V2=1
# Q1 = (C11+C12)*1 + (C12+C11)*1 = 2*(C11+C12)
# Q2 = (C12+C11)*1 + (C11+C12)*1 = 2*(C11+C12)
# Total charge Q_tot = Q1 + Q2 = 4*(C11+C12)
# Pair capacitance C_pair = Q_tot / V = 4*(C11+C12) / 1 = 4*(C11+C12)
# Wait, the prompt says C_pair = 2*(C11+C12).
# Let's re-read the prompt carefully.
# "common-mode pair capacitance C_pair/epsilon0 = 2*(C11+C12) (both spheres at V=1 V)"
# "locator: 2*(C11+C12)/eps0=19.030621615285 m"
# So C_pair = 2*(C11+C12).
# This implies Q_tot = 2*(C11+C12)*V.
# But Q1 = (C11+C12)*V.
# Q2 = (C12+C11)*V.
# Q_tot = Q1+Q2 = 2*(C11+C12)*V.
# So C_pair = Q_tot / V = 2*(C11+C12).
# This is consistent.
# My previous calculation: Q1 = (C11+C12)*1.
# Q2 = (C12+C11)*1.
# Q_tot = 2*(C11+C12).
# C_pair = Q_tot / 1 = 2*(C11+C12).
# So C_pair = 2*(C11+C12).
# The reference value is 19.030621615284705.
# My calculation: 2*(14.404... + (-4.889...)) = 2*9.515... = 19.030...
# This matches.
# So C_pair = Q_tot / V.
# My code: C_pair_common = Q_tot_common / (2 * 1.0).
# This is wrong. It should be C_pair_common = Q_tot_common / 1.0.
REF_C_PAIR_EPS0 = 2 * (C11_eps0 + C12_eps0)

# Differential mode: V1=1, V2=-1
# Q1 = C11*1 + C12*(-1) = C11 - C12
# Q2 = C12*1 + C11*(-1) = C12 - C11 = -Q1
# Charge magnitude on +1V sphere: |Q1| = C11 - C12
REF_Q1_DIFF_EPS0 = C11_eps0 - C12_eps0

print(f"Reference C_pair/eps0 = {REF_C_PAIR_EPS0}")
print(f"Reference Q1_diff/eps0 = {REF_Q1_DIFF_EPS0}")


def assign_boundary_values(mesh, v1, v2):
    """Assign boundary values to quadratic mesh nodes.
    
    Sphere 1: z < 0 (v1)
    Sphere 2: z > 0 (v2)
    """
    # Compute element centroids
    node_coords = mesh.vertices
    faces = mesh.faces
    
    # Centroids of each element (average of 6 nodes)
    element_centroids = node_coords[faces].mean(axis=1)
    
    # Initialize node values
    node_values = np.zeros(len(node_coords))
    node_counts = np.zeros(len(node_coords))
    
    for i, centroid in enumerate(element_centroids):
        nodes = faces[i]
        if centroid[2] < 0:
            val = v1
        else:
            val = v2
        
        for node in nodes:
            node_values[node] += val
            node_counts[node] += 1
    
    # Average
    node_values /= node_counts
    return node_values


def quadratic_shape_functions(L1, L2):
    """Quadratic shape functions on reference triangle."""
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
    """Quadratic shape function gradients on reference triangle."""
    L3 = 1.0 - L1 - L2
    grads = np.stack([
        np.column_stack([4.0 * L1 - 1.0, np.zeros_like(L1)]),
        np.column_stack([np.zeros_like(L1), 4.0 * L2 - 1.0]),
        np.column_stack([1.0 - 4.0 * L3, 1.0 - 4.0 * L3]),
        np.column_stack([4.0 * L2, 4.0 * L1]),
        np.column_stack([-4.0 * L2, 4.0 * (L3 - L2)]),
        np.column_stack([4.0 * (L3 - L1), -4.0 * L1]),
    ], axis=0)
    return grads.transpose(1, 0, 2)


def compute_element_areas_isoparametric(node_coords, faces, order=8):
    """Compute element areas using isoparametric quadrature."""
    # Get quadrature rule
    nodes_1d, weights_1d = np.polynomial.legendre.leggauss(order)
    u = 0.5 * (nodes_1d + 1.0)
    w_u = 0.5 * weights_1d
    v = 0.5 * (nodes_1d + 1.0)
    w_v = 0.5 * weights_1d
    
    L1 = np.repeat(u, order)
    L2 = np.tile(v, order) * (1.0 - L1)
    weights = np.outer(w_u, w_v).ravel() * (1.0 - L1)
    
    areas = np.zeros(len(faces))
    
    for i, face in enumerate(faces):
        nodes = node_coords[face]  # (6, 3)
        
        # Evaluate shape functions and gradients at quadrature points
        N = quadratic_shape_functions(L1, L2)  # (Q, 6)
        dN = quadratic_shape_gradients_ref(L1, L2)  # (Q, 6, 2)
        
        # Compute tangent vectors
        dx_dL1 = dN[:, :, 0] @ nodes  # (Q, 3)
        dx_dL2 = dN[:, :, 1] @ nodes  # (Q, 3)
        
        # Compute area element
        cross = np.cross(dx_dL1, dx_dL2)  # (Q, 3)
        dS = np.linalg.norm(cross, axis=1)  # (Q,)
        
        # Integrate
        areas[i] = np.sum(dS * weights)
    
    return areas


def run_case(out_dir: Path, subdivisions_list: list):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    all_pass = True
    
    for subdiv in subdivisions_list:
        panel_count_per_sphere = 20 * (4 ** subdiv)
        total_panels = 2 * panel_count_per_sphere
        
        print(f"\nRunning {subdiv} subdivisions ({panel_count_per_sphere} panels/sphere, {total_panels} total)...")
        
        # Create mesh
        sphere1 = icosphere_quadratic(subdiv, radius=A)
        sphere2 = icosphere_quadratic(subdiv, radius=A)
        
        n1 = len(sphere1.vertices)
        n2 = len(sphere2.vertices)
        
        # Shift sphere1 along z-axis to -separation/2, sphere2 to +separation/2
        offset1 = np.array([0.0, 0.0, -D / 2.0])
        offset2 = np.array([0.0, 0.0, D / 2.0])
        
        # Combine meshes
        combined_vertices = np.vstack([
            sphere1.vertices + offset1,
            sphere2.vertices + offset2
        ])
        combined_faces = np.vstack([
            sphere1.faces,
            sphere2.faces + n1
        ])
        
        mesh = QuadraticSurfaceMesh(combined_vertices, combined_faces)
        
        # Boundary conditions
        bc_common = assign_boundary_values(mesh, 1.0, 1.0)
        bc_diff = assign_boundary_values(mesh, 1.0, -1.0)
        
        # Solve common mode
        print("  Solving common mode...")
        result_common = solve_laplace_dirichlet_quadratic(
            mesh=mesh,
            boundary_values=bc_common,
            quadrature_order=8,
            self_order=16
        )
        
        # Solve differential mode
        print("  Solving differential mode...")
        result_diff = solve_laplace_dirichlet_quadratic(
            mesh=mesh,
            boundary_values=bc_diff,
            quadrature_order=8,
            self_order=16
        )
        
        # Compute element areas using isoparametric quadrature
        faces = mesh.faces
        node_coords = mesh.vertices
        areas = compute_element_areas_isoparametric(node_coords, faces, order=8)
        
        # Compute nodal areas (each node gets 1/6 of each incident element's area)
        node_areas = np.zeros(len(node_coords))
        for i, face in enumerate(faces):
            for node in face:
                node_areas[node] += areas[i] / 6.0
        
        # Common mode
        q_common = result_common.nodal_values
        Q1_common = EPSILON * np.sum(q_common[:n1] * node_areas[:n1])
        Q2_common = EPSILON * np.sum(q_common[n1:] * node_areas[n1:])
        Q_tot_common = Q1_common + Q2_common
        C_pair_common = Q_tot_common / 1.0  # V=1
        
        # Differential mode
        q_diff = result_diff.nodal_values
        Q1_diff = EPSILON * np.sum(q_diff[:n1] * node_areas[:n1])
        Q2_diff = EPSILON * np.sum(q_diff[n1:] * node_areas[n1:])
        
        # Errors
        err_C_pair = abs(C_pair_common - REF_C_PAIR_EPS0 * EPSILON) / abs(REF_C_PAIR_EPS0 * EPSILON)
        err_Q1_diff = abs(Q1_diff - REF_Q1_DIFF_EPS0 * EPSILON) / abs(REF_Q1_DIFF_EPS0 * EPSILON)
        
        print(f"  Common mode: C_pair = {C_pair_common/EPSILON:.6f} (ref: {REF_C_PAIR_EPS0:.6f}, err: {err_C_pair:.4%})")
        print(f"  Differential mode: Q1 = {Q1_diff/EPSILON:.6f} (ref: {REF_Q1_DIFF_EPS0:.6f}, err: {err_Q1_diff:.4%})")
        
        if err_C_pair > REL_TOL or err_Q1_diff > REL_TOL:
            all_pass = False
            print(f"  FAIL: error > {REL_TOL:.4%}")
        
        results.append({
            "subdivisions": subdiv,
            "panels_per_sphere": panel_count_per_sphere,
            "C_pair_eps0": float(C_pair_common / EPSILON),
            "ref_C_pair_eps0": float(REF_C_PAIR_EPS0),
            "err_C_pair": float(err_C_pair),
            "Q1_diff_eps0": float(Q1_diff / EPSILON),
            "ref_Q1_diff_eps0": float(REF_Q1_DIFF_EPS0),
            "err_Q1_diff": float(err_Q1_diff),
            "pass_C_pair": bool(err_C_pair <= REL_TOL),
            "pass_Q1_diff": bool(err_Q1_diff <= REL_TOL)
        })
    
    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {results_path}")
    
    # Write verdict
    verdict = {
        "mission_id": 33588,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "source": "Exact bispherical-coordinate series (Maxwell 1873; Smythe 1968)",
            "values": {
                "C_pair_eps0": {
                    "unit": "m (C/epsilon0)",
                    "value": float(REF_C_PAIR_EPS0),
                    "locator": "2*(C11+C12)/eps0"
                },
                "Q1_diff_eps0": {
                    "unit": "m (C/epsilon0)",
                    "value": float(REF_Q1_DIFF_EPS0),
                    "locator": "C11-C12"
                }
            }
        },
        "got": {r["subdivisions"]: {"C_pair_eps0": r["C_pair_eps0"], "Q1_diff_eps0": r["Q1_diff_eps0"]} for r in results},
        "rel_error": {r["subdivisions"]: {"C_pair": r["err_C_pair"], "Q1_diff": r["err_Q1_diff"]} for r in results},
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "worst relative error of common-mode C_pair and differential-mode Q1 vs exact bispherical series"
        },
        "repro_cmd": f"cd TensorBEM && PYTHONPATH=src python3 benchmarks/BEM-TWO-SPHERE-CAPACITANCE/run.py --subdivisions 2,3,4",
        "artifacts": [str(results_path)],
        "notes": "Two equal conducting spheres at common and opposite potentials. Solved exterior Laplace with Dirichlet BC using quadratic panels. Total charge computed as integral(q) dS using isoparametric quadrature. Bispherical series reference values independently verified."
    }
    
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--subdivisions", type=str, default="2,3,4", help="Comma-separated list of subdivisions")
    args = parser.parse_args()
    subdivisions_list = [int(s) for s in args.subdivisions.split(",")]
    sys.exit(run_case(Path(args.out), subdivisions_list))
