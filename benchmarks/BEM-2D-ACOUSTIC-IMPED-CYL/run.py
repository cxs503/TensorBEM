#!/usr/bin/env python3
"""Benchmark: 2-D impedance cylinder acoustic scattering.

Verifies the TensorBEM Helmholtz impedance-BC solver against the exact
Hankel-series solution for a circular cylinder with specific-impedance
boundary condition  dp/dn + i*eta*k*p = 0  (applied to the TOTAL field),
excited by a plane wave incident along +x (incident_angle = 0).

Root-cause fixes applied this round (m34979), all verified against the
independent exact Hankel series:
  1. BIE sign: the direct total-potential BIE is
         (1/2 I - H_k - i*eta*k*S_k) phi = phi_I
     (the previous round used +i*eta*k*S_k, giving ~118% boundary error).
  2. Far-field representation formula:
         phi_S(x) = H_k(x) @ phi_S - S_k(x) @ dphi_S/dn
     (the previous round used S @ dphi_S/dn + H @ phi_S, wrong S sign).
  3. Scattered normal derivative from the BC on the TOTAL field:
         dphi_S/dn = -i*eta*k*(phi_S + phi_I) - dphi_I/dn
     (the previous round dropped the -i*eta*k*phi_I term).

Usage:
    python run.py [--a RADIUS] [--ka KA] [--eta IMPEDANCE]
                  [--panels N] [--panel-nodes Q] [--json FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import jv, hankel1

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import (
    solve_helmholtz_impedance,
    helmholtz_impedance_far_field,
)

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def _jn_prime(n: int, x: float) -> float:
    return 0.5 * (jv(n - 1, x) - jv(n + 1, x))


def _hn1_prime(n: int, x: float) -> complex:
    return 0.5 * (hankel1(n - 1, x) - hankel1(n + 1, x))


def exact_hankel_series(
    ka: float, eta: float, kr: float, theta: float, n_max: int = 80
) -> complex:
    """Exact scattered pressure, +x incident plane wave, total-field impedance BC.

    A_n = -i^n [J_n'(ka) + i*eta*ka*J_n(ka)] / [H_n^(1)'(ka) + i*eta*ka*H_n^(1)(ka)]
    p_s(r, theta) = sum_{n=-inf}^{inf} A_n H_n^(1)(kr) exp(i n theta)
    """
    total = 0j
    for n in range(-n_max, n_max + 1):
        an = (
            (-1j ** n)
            * (_jn_prime(n, ka) + 1j * eta * ka * jv(n, ka))
            / (_hn1_prime(n, ka) + 1j * eta * ka * hankel1(n, ka))
        )
        total += an * hankel1(n, kr) * np.exp(1j * n * theta)
    return total


def run_benchmark(
    a: float = 0.1,
    ka: float = 1.0,
    eta: float = 0.5,
    panels: int = 1024,
    panel_nodes: int = 12,
    k_rad_m: float = 10.0,
    angles_deg: list[int] | None = None,
) -> dict:
    """Run the impedance cylinder benchmark at one mesh density."""
    if angles_deg is None:
        angles_deg = [0, 90, 180]

    k = ka / a
    r_obs = k_rad_m / k  # = 10*a for ka=1, k_rad_m=10
    kr_obs = k * r_obs

    mesh = regular_polygon(panel_count=panels, radius=a)
    result = solve_helmholtz_impedance(
        mesh=mesh,
        wavenumber=k,
        impedance=eta,
        incident_angle=0.0,
        panel_nodes=panel_nodes,
        chief_points="auto",
    )

    obs = np.array([
        [r_obs * math.cos(math.radians(d)), r_obs * math.sin(math.radians(d))]
        for d in angles_deg
    ])
    ps_bem = helmholtz_impedance_far_field(mesh, result, obs, panel_nodes=panel_nodes)

    exact = {
        f"theta_{d}": complex(exact_hankel_series(ka, eta, kr_obs, math.radians(d)))
        for d in angles_deg
    }
    bem = {f"theta_{d}": complex(v) for d, v in zip(angles_deg, ps_bem)}

    errors = {}
    for d in angles_deg:
        key = f"theta_{d}"
        em, bm = abs(exact[key]), abs(bem[key])
        errors[key] = {
            "exact_magnitude": em,
            "bem_magnitude": bm,
            "relative_error": abs(bm - em) / em if em > 0 else float("inf"),
        }

    rel_tol = 0.02
    max_error = max(e["relative_error"] for e in errors.values())
    return {
        "params": {
            "a": a, "ka": ka, "eta": eta, "panels": panels,
            "panel_nodes": panel_nodes, "k_rad_m": k_rad_m,
            "angles_deg": angles_deg,
        },
        "exact": exact,
        "bem": bem,
        "errors": errors,
        "tolerance": rel_tol,
        "max_relative_error": max_error,
        "passed": bool(max_error <= rel_tol),
        "condition_number": result.condition_number,
        "boundary_relative_residual": result.boundary_relative_residual,
    }


def _cx(v: complex) -> dict:
    return {"real": float(v.real), "imag": float(v.imag)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="2-D impedance cylinder acoustic scattering benchmark"
    )
    parser.add_argument("--a", type=float, default=0.1)
    parser.add_argument("--ka", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--panels", type=int, default=1024)
    parser.add_argument("--panel-nodes", type=int, default=12)
    parser.add_argument("--k-rad-m", type=float, default=10.0)
    parser.add_argument("--angles", type=int, nargs="+", default=[0, 90, 180])
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    results = run_benchmark(
        a=args.a, ka=args.ka, eta=args.eta, panels=args.panels,
        panel_nodes=args.panel_nodes, k_rad_m=args.k_rad_m,
        angles_deg=args.angles,
    )

    print("=== BEM-2D-ACOUSTIC-IMPED-CYL Benchmark ===")
    print(f"a={args.a}m ka={args.ka} eta={args.eta} panels={args.panels}")
    for d in args.angles:
        key = f"theta_{d}"
        e = results["errors"][key]
        status = "PASS" if e["relative_error"] <= results["tolerance"] else "FAIL"
        print(
            f"  theta={d:3d}: exact={e['exact_magnitude']:.6f} "
            f"BEM={e['bem_magnitude']:.6f} rel_err={e['relative_error']:.4f} [{status}]"
        )
    print(f"Max rel err={results['max_relative_error']:.4f} "
          f"tol={results['tolerance']} -> {'PASS' if results['passed'] else 'FAIL'}")
    print(f"cond={results['condition_number']:.3e} "
          f"bnd_res={results['boundary_relative_residual']:.3e}")

    if args.json:
        out = {
            "params": results["params"],
            "exact": {k: _cx(v) for k, v in results["exact"].items()},
            "bem": {k: _cx(v) for k, v in results["bem"].items()},
            "errors": results["errors"],
            "tolerance": results["tolerance"],
            "max_relative_error": results["max_relative_error"],
            "passed": results["passed"],
            "condition_number": results["condition_number"],
            "boundary_relative_residual": results["boundary_relative_residual"],
        }
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Results written to {args.json}")
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
