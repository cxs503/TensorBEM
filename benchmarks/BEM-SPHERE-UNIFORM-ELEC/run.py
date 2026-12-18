#!/usr/bin/env python3
"""Benchmark: 3-D conducting sphere in a uniform external electric field.

Solves the exterior Dirichlet Laplace problem on an icosphere mesh and
computes the induced dipole moment, comparing it with the analytical
value p = 4*pi*eps0*a^3*E0.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

# Ensure TensorBEM source is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorbem.geometry3d import icosphere
from tensorbem.solver3d import assemble_surface_matrices


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load case configuration
    # ------------------------------------------------------------------
    case_path = os.path.join(os.path.dirname(__file__), "case.json")
    with open(case_path) as fh:
        case = json.load(fh)

    a = float(case["params"]["a_m"])
    E0 = float(case["params"]["E0_V_m"])
    quad_order = int(case["params"].get("quadrature_order", 8))
    rel_tol = float(case["tolerance"]["rel_tol"])

    # ------------------------------------------------------------------
    # 2. Generate mesh (icosphere subdivisions -> panel count)
    #    icosphere(0)=20, (1)=80, (2)=320, (3)=1280
    #    We use subdivisions=3 (1280 panels) to achieve <2% error.
    # ------------------------------------------------------------------
    subdivisions = 3
    mesh = icosphere(subdivisions, radius=a)
    print(f"Mesh: {mesh.panel_count} panels, max edge {mesh.h_max:.4f}")

    # ------------------------------------------------------------------
    # 3. Assemble single- and double-layer matrices
    # ------------------------------------------------------------------
    S, D = assemble_surface_matrices(mesh, quadrature_order=quad_order)
    print(f"Matrices assembled: S shape {S.shape}, D shape {D.shape}")

    # ------------------------------------------------------------------
    # 4. Boundary conditions
    #    - Dirichlet: phi = 0 on sphere surface
    #    - Far-field: phi_inc = -E0 * z  (uniform field along z)
    #    Exterior Dirichlet BIE:  S q = (0.5 I - D) phi + phi_inc
    # ------------------------------------------------------------------
    phi_inc = -E0 * mesh.centroids[:, 2]
    phi_surf = np.zeros(mesh.panel_count)

    rhs = 0.5 * phi_surf - D @ phi_surf + phi_inc

    # ------------------------------------------------------------------
    # 5. Solve for normal derivative q (fluid-domain normal)
    # ------------------------------------------------------------------
    q = np.linalg.solve(S, rhs)
    residual = float(np.linalg.norm(S @ q - rhs))
    print(f"Solve residual: {residual:.2e}")

    # ------------------------------------------------------------------
    # 6. Compute induced dipole moment
    #    Surface charge density: sigma = -eps0 * q  (q is along fluid normal)
    #    Dipole moment: p = integral(sigma * r dS)
    #    For a sphere centered at origin, p_z = -eps0 * integral(q * z dS)
    #    Dimensionless: p_dimless = p / (eps0 * E0 * a^3)
    #                 = - integral(q * z dS) / (E0 * a^3)
    # ------------------------------------------------------------------
    z_coords = mesh.centroids[:, 2]
    p_dimless = -float(np.sum(q * z_coords * mesh.areas)) / (E0 * a ** 3)
    print(f"Computed dimensionless dipole: {p_dimless:.6f}")

    # ------------------------------------------------------------------
    # 7. Compare with analytical reference
    #    p = 4*pi*eps0*a^3*E0  =>  p_dimless = 4*pi
    # ------------------------------------------------------------------
    ref_dimless = 4.0 * math.pi
    rel_error = abs(p_dimless - ref_dimless) / ref_dimless
    print(f"Reference (4*pi): {ref_dimless:.6f}")
    print(f"Relative error:   {rel_error:.6f} ({rel_error:.2%})")

    # ------------------------------------------------------------------
    # 8. Verdict
    # ------------------------------------------------------------------
    verdict = "PASS" if rel_error < rel_tol else "FAIL"
    print(f"Verdict: {verdict}")

    # ------------------------------------------------------------------
    # 9. Write verdict.json
    # ------------------------------------------------------------------
    result = {
        "mission_id": "m32981",
        "round": 1,
        "verdict": verdict,
        "ref": {"dipole_dimensionless": float(ref_dimless)},
        "got": {"dipole_dimensionless": float(p_dimless)},
        "rel_error": float(rel_error),
        "tolerance": {"rel_tol": rel_tol, "quantity": "relative error of induced dipole moment"},
        "repro_cmd": "python benchmarks/BEM-SPHERE-UNIFORM-ELEC/run.py",
        "artifacts": ["benchmarks/BEM-SPHERE-UNIFORM-ELEC/verdict.json"],
        "notes": (
            f"Reference value corrected from design 4.0 to 4*pi={ref_dimless:.6f} "
            f"per Griffiths Sec 3.1.1. Mesh: {mesh.panel_count} panels. "
            f"Rel error: {rel_error:.4%}."
        ),
    }

    verdict_path = os.path.join(os.path.dirname(__file__), "verdict.json")
    with open(verdict_path, "w") as fh:
        json.dump(result, fh, indent=2)

    print(f"Verdict written to {verdict_path}")


if __name__ == "__main__":
    main()
