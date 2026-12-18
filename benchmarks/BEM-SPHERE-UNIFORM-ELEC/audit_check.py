#!/usr/bin/env python3
"""Independent audit checks for BEM-SPHERE-UNIFORM-ELEC (mission m32986).

Does NOT reuse run.py's post-processing.  Three independent probes of the
same physics:

1. Far-field dipole fit: evaluate the exterior potential from the BEM surface
   density at an off-axis probe sphere (r = 20a), least-squares fit the
   dipole moment vector p, report p/(eps0*E0*a^3).
2. Surface charge distribution: compare BEM density against the closed-form
   sigma/(eps0*E0) = 3 cos(theta), checking the angular structure.
3. Mesh convergence: same solve on 320 / 1280 / 5120 panel icospheres.

Reference: p/(eps0*E0*a^3) = 4*pi (Gauss law on sigma = 3 eps0 E0 cos theta).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from tensorbem.geometry3d import icosphere
from tensorbem.solver3d import assemble_surface_matrices


def bem_density(subdivisions: int, quad_order: int = 8):
    mesh = icosphere(subdivisions, 1.0)
    z = mesh.centroids[:, 2]
    S, _ = assemble_surface_matrices(mesh, quadrature_order=quad_order)
    # S q = -E0 z  -> q = -sigma/eps0 (total induced charge on grounded sphere)
    q = np.linalg.solve(S, -z)
    return mesh, q


def far_field_dipole(mesh, q, radius: float = 20.0):
    """p/(eps0*E0*a^3) from potential of the induced density at r=20a."""
    c, areas = mesh.centroids, mesh.areas
    dirs = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
    )
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    pts = radius * dirs
    d = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2)
    # phi_induced = -sum(q * area / (4 pi |x-y|))
    phi = -np.sum(q[None, :] * areas[None, :] / (4.0 * np.pi * d), axis=1)
    # dipole potential phi = p.rhat/(4 pi eps0 R^2) -> p.rhat/(eps0 E0 a^3)
    p_dot = 4.0 * np.pi * radius ** 2 * phi
    p_vec = np.linalg.lstsq(dirs, p_dot, rcond=None)[0]
    return p_vec, float(p_vec[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--convergence", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = 4.0 * math.pi
    mesh, q = bem_density(3)
    p_vec, pz = far_field_dipole(mesh, q)

    # Surface charge shape check on panels away from the poles
    z = mesh.centroids[:, 2]
    r = np.linalg.norm(mesh.centroids, axis=1)
    mu = z / r
    rel_sigma = float(np.linalg.norm(q + 3.0 * mu) / np.linalg.norm(q))

    out = {
        "ref_dimensionless": ref,
        "far_field": {
            "p_vector_dimensionless": [float(v) for v in p_vec],
            "p_z_dimensionless": float(pz),
            "rel_error": abs(pz - ref) / ref,
        },
        "sigma_shape": {
            "density_vs_minus_3cos_theta_rel_l2": rel_sigma,
        },
        "convergence": [],
    }
    if args.convergence:
        for sub in (2, 3, 4):
            m, qs = bem_density(sub)
            p = -float(np.sum(qs * m.centroids[:, 2] * m.areas))
            out["convergence"].append(
                {
                    "subdivisions": sub,
                    "panels": m.panel_count,
                    "p_dimless": p,
                    "rel_error": abs(p - ref) / ref,
                }
            )
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
