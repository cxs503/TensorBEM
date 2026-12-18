#!/usr/bin/env python3
"""BEM-SPHERE-IRREGULAR-KA-CHIEF benchmark runner.

Rigid sphere scattering at ka=pi (first irregular frequency).
CHIEF-augmented solve vs Mie series, with unaugmented control.

Usage:
    PYTHONPATH=src python3 benchmarks/BEM-SPHERE-IRREGULAR-KA-CHIEF/run.py [--a RADIUS] [--ka KA] [--subdivisions N ...] [--n-chief N] [--json PATH]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from tensorbem.acoustic3d import (
    rigid_sphere_scattering_cross_section,
    solve_rigid_scattering,
    scattering_cross_section,
)
from tensorbem.geometry3d import icosphere


def run_case(
    radius: float = 1.0,
    ka: float = math.pi,
    subdivisions: list[int] = [2, 3],
    n_chief: int = 5,
    n_theta: int = 24,
    n_phi: int = 48,
    direction: list[float] | None = None,
    json_path: str | None = None,
) -> dict:
    """Run the BEM-SPHERE-IRREGULAR-KA-CHIEF benchmark."""

    if direction is None:
        direction = [1.0, 0.0, 0.0]
    direction = np.array(direction, dtype=float)
    norm = np.linalg.norm(direction)
    direction = direction / norm

    k = ka / radius  # wavenumber
    sigma_mie = rigid_sphere_scattering_cross_section(k, radius)

    results = {
        "benchmark": "BEM-SPHERE-IRREGULAR-KA-CHIEF",
        "params": {
            "radius_m": radius,
            "ka": ka,
            "wavenumber_rad_m": k,
            "incident_direction": direction.tolist(),
            "n_chief": n_chief,
            "far_field_quadrature": {"n_theta": n_theta, "n_phi": n_phi},
        },
        "reference": {
            "sigma_mie_m2": sigma_mie,
            "sigma_normalized": sigma_mie / (math.pi * radius**2),
        },
        "runs": [],
    }

    for sub in subdivisions:
        # Build mesh
        mesh = icosphere(sub, radius)
        n_panels = int(mesh.panel_count)
        print(f"  Mesh: subdivisions={sub}, panels={n_panels}")

        # --- Control run (no CHIEF) ---
        t0 = time.time()
        sol_control = solve_rigid_scattering(
            mesh,
            k,
            direction,
            chief_points=np.zeros((0, 3)),  # empty = unaugmented
            n_chief=0,
            diagnostics=False,
        )
        t_control = time.time() - t0
        sigma_control = scattering_cross_section(
            mesh, k, sol_control.phi, sol_control.normal_velocity,
            n_theta=n_theta, n_phi=n_phi,
        )
        err_control = abs(sigma_control / sigma_mie - 1.0)
        print(f"  Control (no CHIEF): sigma={sigma_control:.6f} m^2, rel_err={err_control:.6f}, time={t_control:.2f}s")

        # --- CHIEF run ---
        t0 = time.time()
        sol_chief = solve_rigid_scattering(
            mesh,
            k,
            direction,
            chief_points=None,  # auto-generate n_chief points
            n_chief=n_chief,
            diagnostics=False,
        )
        t_chief = time.time() - t0
        sigma_chief = scattering_cross_section(
            mesh, k, sol_chief.phi, sol_chief.normal_velocity,
            n_theta=n_theta, n_phi=n_phi,
        )
        err_chief = abs(sigma_chief / sigma_mie - 1.0)
        print(f"  CHIEF (n={n_chief}): sigma={sigma_chief:.6f} m^2, rel_err={err_chief:.6f}, time={t_chief:.2f}s")

        results["runs"].append({
            "subdivisions": sub,
            "panels": n_panels,
            "control": {
                "sigma_m2": sigma_control,
                "rel_error": err_control,
                "time_s": t_control,
                "chief_used": 0,
            },
            "chief": {
                "sigma_m2": sigma_chief,
                "rel_error": err_chief,
                "time_s": t_chief,
                "chief_used": sol_chief.chief_used,
                "boundary_residual": sol_chief.boundary_relative_residual,
                "chief_residual": sol_chief.chief_relative_residual,
                "solve_path": sol_chief.solve_path,
            },
        })

    # Verdict
    tol_chief = 0.02
    tol_control_fail = 0.05
    chief_pass = all(r["chief"]["rel_error"] <= tol_chief for r in results["runs"])
    control_fail = all(r["control"]["rel_error"] > tol_control_fail for r in results["runs"])
    verdict = "PASS" if (chief_pass and control_fail) else "FAIL"

    results["verdict"] = {
        "result": verdict,
        "chief_pass": chief_pass,
        "control_fail": control_fail,
        "tolerance_chief": tol_chief,
        "tolerance_control_fail": tol_control_fail,
    }

    # Write JSON if requested
    if json_path:
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults written to {json_path}")

    print(f"\nVerdict: {verdict}")
    if not chief_pass:
        print("  FAIL: CHIEF runs did not meet 2% tolerance")
    if not control_fail:
        print("  FAIL: Control runs did not exceed 5% error floor")

    return results


def main():
    parser = argparse.ArgumentParser(description="BEM-SPHERE-IRREGULAR-KA-CHIEF benchmark")
    parser.add_argument("--a", type=float, default=1.0, help="Sphere radius (m)")
    parser.add_argument("--ka", type=float, default=math.pi, help="ka product")
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[2, 3], help="Icosphere subdivisions")
    parser.add_argument("--n-chief", type=int, default=5, help="Number of CHIEF points")
    parser.add_argument("--n-theta", type=int, default=24, help="Far-field theta points")
    parser.add_argument("--n-phi", type=int, default=48, help="Far-field phi points")
    parser.add_argument("--direction", type=float, nargs=3, default=[1.0, 0.0, 0.0], help="Incident direction")
    parser.add_argument("--json", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_case(
        radius=args.a,
        ka=args.ka,
        subdivisions=args.subdivisions,
        n_chief=args.n_chief,
        n_theta=args.n_theta,
        n_phi=args.n_phi,
        direction=args.direction,
        json_path=args.json,
    )


if __name__ == "__main__":
    main()
