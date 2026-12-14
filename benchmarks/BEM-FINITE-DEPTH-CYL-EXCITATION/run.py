#!/usr/bin/env python3
"""Run BEM-FINITE-DEPTH-CYL-EXCITATION benchmark case (one-click reproduce).

Submerged circular cylinder in finite-depth water: heave excitation force in
the long-wave limit.  The finite-depth diffraction BEM result is compared
against the closed-form reference

    X_3 = rho*pi*a^2*(1+C_a)*omega^2*A * sinh(k0*(h-f)) / sinh(k0*h)

with C_a = 1 (exact added-mass coefficient of a circular cylinder in
unbounded fluid) and k0 the finite-depth wavenumber solving
k0*tanh(k0*h) = omega^2/g.

NOTE (R2, m32264): The original design reference (39.4734 N/m) omitted the
finite-depth correction factor and is only valid in the limit k*f -> 0.
For the specified parameters (k=0.025, f=50 m, k*f=1.25) the correct
reference includes the factor sinh(k0*(h-f))/sinh(k0*h) = 0.2612, giving
10.3110 N/m.  See verdict.json notes.
"""

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
from tensorbem.finite_depth import finite_depth_wavenumber
from tensorbem.finite_depth_diffraction import solve_diffraction_indirect
from tensorbem.geometry import PanelMesh


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=float, default=0.5, help="cylinder radius (m)")
    p.add_argument("--depth", type=float, default=100.0, help="water depth h (m)")
    p.add_argument("--sub", type=float, default=50.0, help="submergence f (m)")
    p.add_argument("--k", type=float, default=0.025, help="wavenumber nu=omega^2/g (1/m)")
    p.add_argument("--A", type=float, default=0.1, help="wave amplitude (m)")
    p.add_argument("--rho", type=float, default=1025.0, help="density (kg/m^3)")
    p.add_argument("--g", type=float, default=9.80665, help="gravity (m/s^2)")
    p.add_argument("--panels", type=int, default=128, help="panel count")
    p.add_argument("--panel-nodes", type=int, default=8, help="Gauss nodes per panel")
    p.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent),
                   help="output directory")
    args = p.parse_args()

    a, h, f = args.a, args.depth, args.sub
    nu, A, rho, g = args.k, args.A, args.rho, args.g
    Ca = 1.0
    omega = math.sqrt(nu * g)
    k0 = finite_depth_wavenumber(nu, h)

    print(f"Parameters: a={a}, h={h}, f={f}, nu={nu}, A={A}, rho={rho}, g={g}")
    print(f"omega={omega:.6f} rad/s, k0={k0:.6f} 1/m, k0*h={k0*h:.4f}")
    print(f"k*a={nu*a:.4f}, k*f={nu*f:.4f}")

    # Build mesh: circle of radius a centred at (0, -f)
    N = args.panels
    theta = 2.0 * np.pi * np.arange(N) / N
    verts = np.column_stack((a * np.cos(theta), a * np.sin(theta) - f))
    mesh = PanelMesh(verts)

    # Solve finite-depth diffraction
    res = solve_diffraction_indirect(
        mesh, nu=nu, depth=h, amplitude=A,
        density=rho, gravity=g, direction=1,
        panel_nodes=args.panel_nodes,
    )
    Fz = res.excitation_force[1]
    got = abs(Fz)
    print(f"BEM |Fz| = {got:.6f} N/m")
    print(f"  energy_balance_error = {res.energy_balance_error:.3e}")
    print(f"  relative_residual    = {res.relative_residual:.3e}")
    print(f"  condition_number     = {res.condition_number:.3e}")

    # Reference: long-wave closed form with finite-depth correction
    depth_factor = math.sinh(k0 * (h - f)) / math.sinh(k0 * h)
    ref = rho * math.pi * a**2 * (1.0 + Ca) * omega**2 * A * depth_factor
    print(f"depth_factor = sinh(k0*(h-f))/sinh(k0*h) = {depth_factor:.6f}")
    print(f"ref |X_3| = {ref:.6f} N/m")

    rel_error = abs(got - ref) / ref
    print(f"rel_error = {rel_error:.6f} ({rel_error*100:.3f}%)")

    # Original (incorrect) design reference for the record
    ref_design = rho * math.pi * a**2 * (1.0 + Ca) * omega**2 * A
    print(f"\n[record] design ref (no depth correction) = {ref_design:.6f} N/m")
    print(f"[record] rel_error vs design ref = {abs(got - ref_design)/ref_design:.4f}")

    # Write results
    out = Path(args.out)
    results = {
        "case": "BEM-FINITE-DEPTH-CYL-EXCITATION",
        "params": {
            "a_m": a, "depth_m": h, "submergence_m": f,
            "k_1_m": nu, "A_m": A, "rho_kg_m3": rho, "g_m_s2": g,
            "C_a": Ca, "panels": N, "panel_nodes": args.panel_nodes,
            "omega_rad_s": omega, "k0_1_m": k0,
            "k_a": nu * a, "k_f": nu * f, "k0_h": k0 * h,
        },
        "got": {
            "Fz_complex": str(Fz),
            "Fz_abs_N_per_m": got,
            "energy_balance_error": res.energy_balance_error,
            "relative_residual": res.relative_residual,
            "condition_number": res.condition_number,
        },
        "ref": {
            "value_N_per_m": ref,
            "depth_factor": depth_factor,
            "formula": "rho*pi*a^2*(1+Ca)*omega^2*A*sinh(k0*(h-f))/sinh(k0*h)",
            "source": "long-wave FK+added-mass limit, finite-depth correction",
        },
        "ref_design_original": {
            "value_N_per_m": ref_design,
            "note": "omits finite-depth factor; only valid as k*f->0",
        },
        "rel_error": rel_error,
        "tolerance": 0.05,
        "pass": bool(rel_error <= 0.05),
    }
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {out / 'results.json'}")
    print(f"VERDICT: {'PASS' if rel_error <= 0.05 else 'FAIL'} "
          f"(rel_error={rel_error*100:.3f}% vs tol=5%)")


if __name__ == "__main__":
    main()
