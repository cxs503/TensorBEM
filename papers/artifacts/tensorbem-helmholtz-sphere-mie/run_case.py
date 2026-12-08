#!/usr/bin/env python3
"""Run a single (ka, subdivisions) BEM case and write a per-case result JSON.

Shard runner for the TENSORBEM-HELMHOLTZ-SPHERE-MIE study (parallel cluster
submission).  Each invocation solves one rigid-sphere scattering case with the
TensorBEM 3-D Helmholtz BEM, computes the total scattering cross-section and
the backscattering intensity, and writes a self-contained per-case JSON that
the merge step (merge.py) assembles into the final results.json.

Usage:
    PYTHONPATH=src python3 run_case.py <ka> <subdivisions> [--out PATH] [--directivity]

Outputs (default: case_result_<ka>_<sub>.json next to this file):
    per-case row with sigma, backscatter, Mie references, residuals, timings
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

CASE = json.loads((HERE / "case.json").read_text())
RADIUS = float(CASE["params"]["radius_m"])
INCIDENT = np.asarray(CASE["params"]["incident_direction"], dtype=float)
BACKSCATTER = np.asarray(CASE["params"]["backscatter_direction"], dtype=float)
SIGMA_TOL = float(CASE["tolerance"]["sigma_rel_tol"])
BACK_TOL = float(CASE["tolerance"]["backscatter_rel_tol"])
N_THETA, N_PHI = 128, 128


def mie_coefficients(ka: float, n_terms: int) -> np.ndarray:
    from scipy.special import spherical_jn, spherical_yn
    out = np.empty(n_terms + 1, dtype=np.complex128)
    for n in range(n_terms + 1):
        dj = float(spherical_jn(n, ka, derivative=True))
        dy = float(spherical_yn(n, ka, derivative=True))
        out[n] = -dj / (dj + 1j * dy)
    return out


def mie_sigma_over_pi_a2(ka: float, n_terms: int = 50) -> float:
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    return float(4.0 / ka**2 * np.sum((2.0 * orders + 1.0) * np.abs(A) ** 2))


def mie_backscatter_intensity(ka: float, n_terms: int = 50) -> float:
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    f = (1.0 / ka) * np.sum((2.0 * orders + 1.0) * A * (-1.0) ** orders)
    return float(np.abs(f) ** 2)


def far_field_sigma(mesh, k, phi, q, n_theta: int = N_THETA, n_phi: int = N_PHI) -> float:
    mu = -1.0 + (np.arange(n_theta) + 0.5) * (2.0 / n_theta)
    az = 2.0 * math.pi * np.arange(n_phi) / n_phi
    MU, AZ = np.meshgrid(mu, az, indexing="ij")
    S = np.sqrt(np.clip(1.0 - MU**2, 0.0, None))
    dirs = np.stack([S * np.cos(AZ), S * np.sin(AZ), MU], axis=2).reshape(-1, 3)
    f = ac.far_field_amplitude(mesh, k, phi, q, dirs)
    f2 = np.abs(f.reshape(n_theta, n_phi)) ** 2
    return float((2.0 / n_theta) * (2.0 * math.pi / n_phi) * f2.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ka", type=float)
    ap.add_argument("subdivisions", type=int)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--directivity", action="store_true")
    args = ap.parse_args()

    ka, sub = args.ka, args.subdivisions
    mesh = icosphere(sub, RADIUS)
    k = ka / RADIUS

    ref_sigma = mie_sigma_over_pi_a2(ka)
    ref_back = mie_backscatter_intensity(ka)
    # cross-check against the repo's own Mie implementation
    repo = ac.rigid_sphere_scattering_cross_section(ka, RADIUS) / (math.pi * RADIUS**2)
    if abs(repo - ref_sigma) / ref_sigma > 1e-5:
        raise RuntimeError(f"repo Mie cross-check failed at ka={ka}: {repo} vs {ref_sigma}")

    t0 = time.time()
    sol = ac.solve_rigid_scattering(mesh, k, INCIDENT)
    t_solve = time.time() - t0
    t0 = time.time()
    sigma = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity)
    t_ff = time.time() - t0
    t0 = time.time()
    f_back = ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, BACKSCATTER[None, :])
    back = float(np.abs(f_back[0]) ** 2)
    t_back = time.time() - t0

    sigma_norm = sigma / (math.pi * RADIUS**2)
    row = {
        "ka": ka,
        "subdivisions": sub,
        "panel_count": int(mesh.panel_count),
        "frequency_hz": k * 1500.0 / (2.0 * math.pi),
        "sigma_m2": sigma,
        "sigma_over_pi_a2": sigma_norm,
        "ref_sigma_over_pi_a2": ref_sigma,
        "sigma_rel_error": abs(sigma_norm - ref_sigma) / ref_sigma,
        "sigma_pass": abs(sigma_norm - ref_sigma) / ref_sigma <= SIGMA_TOL,
        "backscatter_intensity": back,
        "ref_backscatter_intensity": ref_back,
        "backscatter_rel_error": abs(back - ref_back) / ref_back,
        "backscatter_pass": abs(back - ref_back) / ref_back <= BACK_TOL,
        "solve_time_s": round(t_solve, 2),
        "far_field_time_s": round(t_ff, 2),
        "backscatter_time_s": round(t_back, 2),
        "boundary_relative_residual": sol.boundary_relative_residual,
        "chief_relative_residual": sol.chief_relative_residual,
        "panels_per_wavelength": sol.panels_per_wavelength,
    }
    if args.directivity:
        from scipy.special import lpmv
        theta = np.linspace(0.0, math.pi, 181)
        dirs = np.stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=1)
        f_bem = np.abs(ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, dirs))
        A = mie_coefficients(ka, 50)
        f_mie = np.zeros_like(theta, dtype=np.complex128)
        for n in range(len(A)):
            f_mie += (2 * n + 1) * A[n] * lpmv(0, n, np.cos(theta))
        f_mie = np.abs(f_mie / ka)
        row["directivity"] = {
            "theta_deg": np.degrees(theta),
            "ff_bem": f_bem,
            "ff_mie": f_mie,
            "max_rel_dev": float(np.max(np.abs(f_bem - f_mie) / f_mie)),
        }

    out = Path(args.out) if args.out else HERE / f"case_result_{ka:g}_{sub}.json"
    out.write_text(json.dumps(row, indent=2, default=str) + "\n")
    print(f"ka={ka} sub={sub} panels={mesh.panel_count} "
          f"sigma/pi={sigma_norm:.6f} ref={ref_sigma:.6f} err={row['sigma_rel_error']*100:.3f}% "
          f"back={back:.6e} ref={ref_back:.6e} err={row['backscatter_rel_error']*100:.3f}% "
          f"[{'PASS' if row['sigma_pass'] and row['backscatter_pass'] else 'FAIL'}] "
          f"({t_solve:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
