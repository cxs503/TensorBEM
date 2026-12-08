#!/usr/bin/env python3
"""Compute the far-field directivity (BEM vs Mie) for all main study cases.

Re-solve each main (ka, subdivisions) case with the TensorBEM 3-D Helmholtz
BEM and evaluate the far-field amplitude |f(theta)| in the plane of incidence
(theta measured from the incident direction).  Compares against the exact Mie
series and writes a per-case directivity JSON that merge.py folds into the
final results.json.

Usage:
    PYTHONPATH=src python3 directivity.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from scipy.special import spherical_jn, spherical_yn, lpmv

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

CASE = json.loads((HERE / "case.json").read_text())
RADIUS = float(CASE["params"]["radius_m"])
INCIDENT = np.asarray(CASE["params"]["incident_direction"], dtype=float)
N_THETA = 181


def mie_coefficients(ka: float, n_terms: int) -> np.ndarray:
    out = np.empty(n_terms + 1, dtype=np.complex128)
    for n in range(n_terms + 1):
        dj = float(spherical_jn(n, ka, derivative=True))
        dy = float(spherical_yn(n, ka, derivative=True))
        out[n] = -dj / (dj + 1j * dy)
    return out


def mie_far_field(ka: float, cos_theta: np.ndarray, n_terms: int = 50) -> np.ndarray:
    A = mie_coefficients(ka, n_terms)
    f = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(len(A)):
        f += (2 * n + 1) * A[n] * lpmv(0, n, cos_theta)
    return f / ka


def main() -> int:
    dirs = []
    for spec in CASE["study"]["main"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        mesh = icosphere(sub, RADIUS)
        k = ka / RADIUS
        t0 = time.time()
        sol = ac.solve_rigid_scattering(mesh, k, INCIDENT)
        t_solve = time.time() - t0
        theta = np.linspace(0.0, math.pi, N_THETA)
        # plane of incidence: x-z plane, theta from +x (incident dir)
        dirs_pts = np.stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=1)
        f_bem = np.abs(ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, dirs_pts))
        f_mie = np.abs(mie_far_field(ka, np.cos(theta)))
        d = {
            "ka": ka,
            "subdivisions": sub,
            "panel_count": int(mesh.panel_count),
            "theta_deg": np.degrees(theta),
            "ff_bem": f_bem,
            "ff_mie": f_mie,
            "max_rel_dev": float(np.max(np.abs(f_bem - f_mie) / f_mie)),
            "solve_time_s": round(t_solve, 2),
        }
        dirs.append(d)
        out = HERE / f"directivity_{ka:g}_{sub}.json"
        out.write_text(json.dumps(d, indent=2, default=str) + "\n")
        print(f"ka={ka} sub={sub} panels={mesh.panel_count} "
              f"max |f| rel dev vs Mie: {d['max_rel_dev']*100:.2f}% ({t_solve:.1f}s)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
