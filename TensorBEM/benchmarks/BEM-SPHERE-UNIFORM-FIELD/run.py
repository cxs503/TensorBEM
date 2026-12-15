#!/usr/bin/env python3
"""Benchmark runner for BEM-SPHERE-UNIFORM-FIELD.

Runs the conducting sphere in a uniform electric field problem for various
icosphere resolutions and checks the induced dipole moment and peak surface
charge density against the exact l=1 closed form.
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

from tensorbem.geometry3d import icosphere
from tensorbem.solver3d import solve_laplace_surface

# --- Constants ---
A = 0.1  # radius in meters
E0 = 1000.0  # far-field electric field in V/m
EPSILON = 8.8541878128e-12  # permittivity in F/m
REL_TOL = 0.02  # 2% tolerance

# --- Reference Values ---
# Exact solutions for a conducting sphere in uniform field E0
# p = 4 * pi * eps * E0 * a^3
# sigma_max = 3 * eps * E0
# phi_max = E0 * a
REF_DIPOLE = 4 * math.pi * EPSILON * E0 * A**3
REF_SIGMA_MAX = 3 * EPSILON * E0
REF_PHI_MAX = E0 * A


def run_case(out_dir: Path, panels_list: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    all_pass = True

    for panels_count in panels_list:
        # Find subdivision n for this panel count
        n = int(math.log2(panels_count / 20) / 2)
        if 20 * (4 ** n) != panels_count:
            raise ValueError(f"Invalid panel count: {panels_count}")
        
        print(f"Running {panels_count} panels (subdivisions={n})...")

        # Generate mesh
        mesh = icosphere(n, radius=A)
        vertices = mesh.vertices
        faces = mesh.faces

        # Compute face centers and normals
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        centers = (v0 + v1 + v2) / 3.0
        normals = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(normals, axis=1)
        normals = normals / areas[:, np.newaxis]

        # Boundary condition: scattered potential phi_scat = -phi_inc = E0 * z
        # This is because phi_tot = phi_inc + phi_scat = 0 on surface
        boundary_values = E0 * centers[:, 2]

        # Solve Laplace exterior problem
        # Note: solver3d returns -d(phi)/dn_body for exterior domain
        result = solve_laplace_surface(
            mesh=mesh,
            boundary_values=boundary_values,
            domain='exterior',
            quadrature_order=8
        )

        # Compute total normal derivative: d(phi_tot)/dn = d(phi_inc)/dn + d(phi_scat)/dn
        # d(phi_inc)/dn = -E0 * cos(theta) = -E0 * (z/r)
        # d(phi_scat)/dn = -result.normal_derivative (sign convention from solver)
        dphi_inc_dn = -E0 * centers[:, 2] / A
        dphi_tot_dn = dphi_inc_dn - result.normal_derivative

        # Surface charge density: sigma = -eps * d(phi_tot)/dn
        sigma = -EPSILON * dphi_tot_dn

        # Compute dipole moment: p = integral(sigma * z) dS
        z = centers[:, 2]
        p = np.sum(sigma * z * areas)

        # Compute peak surface charge density
        sigma_max = np.max(np.abs(sigma))

        # Compute errors
        err_p = abs(p - REF_DIPOLE) / abs(REF_DIPOLE)
        err_sigma = abs(sigma_max - REF_SIGMA_MAX) / abs(REF_SIGMA_MAX)

        print(f"  Dipole: {p:.6e} (ref: {REF_DIPOLE:.6e}, err: {err_p:.4%})")
        print(f"  Sigma_max: {sigma_max:.6e} (ref: {REF_SIGMA_MAX:.6e}, err: {err_sigma:.4%})")

        if err_p > REL_TOL or err_sigma > REL_TOL:
            all_pass = False
            print(f"  FAIL: error > {REL_TOL:.4%}")

        results.append({
            "panels": int(panels_count),
            "p": float(p),
            "ref_p": float(REF_DIPOLE),
            "err_p": float(err_p),
            "sigma_max": float(sigma_max),
            "ref_sigma_max": float(REF_SIGMA_MAX),
            "err_sigma": float(err_sigma),
            "pass_p": bool(err_p <= REL_TOL),
            "pass_sigma_max": bool(err_sigma <= REL_TOL)
        })

    # Write results
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict
    verdict = {
        "mission_id": 32199,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "source": "Classical electrostatics; Jackson, Classical Electrodynamics, 3rd ed., Sec 11.1",
            "values": {
                "dipole_moment": {
                    "unit": "C.m",
                    "value": float(REF_DIPOLE),
                    "locator": "p=4*pi*eps*E0*a^3"
                },
                "sigma_max": {
                    "unit": "C/m^2",
                    "value": float(REF_SIGMA_MAX),
                    "locator": "sigma_max=3*eps*E0"
                },
                "phi_max": {
                    "unit": "V",
                    "value": float(REF_PHI_MAX),
                    "locator": "phi_max=E0*a"
                }
            }
        },
        "got": {r["panels"]: {"p": r["p"], "sigma_max": r["sigma_max"]} for r in results},
        "rel_error": {r["panels"]: {"p": r["err_p"], "sigma_max": r["err_sigma"]} for r in results},
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of {dipole moment p, sigma_max} vs l=1 closed form"
        },
        "repro_cmd": f"PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-SPHERE-UNIFORM-FIELD/run.py --out TensorBEM/benchmarks/BEM-SPHERE-UNIFORM-FIELD --panels 20 80 320 1280 5120",
        "artifacts": [str(results_path)],
        "notes": f"Conducting sphere in uniform field. Solved exterior Laplace with Dirichlet BC (phi_scat = E0*z). Dipole moment computed as integral(sigma*z). Peak charge density from max(abs(sigma)). Sign convention: solver returns -dphi/dn_body."
    }

    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="TensorBEM/benchmarks/BEM-SPHERE-UNIFORM-FIELD")
    parser.add_argument("--panels", nargs="+", type=int, default=[20, 80, 320, 1280, 5120])
    args = parser.parse_args()
    sys.exit(run_case(Path(args.out), args.panels))
