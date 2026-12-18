#!/usr/bin/env python3
"""Run BEM-FD-CYL-RAD-SWAY benchmark case (one-click reproduce).

Finite-depth 2-D submerged cylinder SWAY radiation.

For each depth h in {4, 8, 20} m the panel BEM
(tensorbem.finite_depth_solver.solve_radiation, direction='sway') is compared
against the independent method-of-fundamental-solutions reference
(tensorbem.finite_depth_solver.radiation_reference, 24 point sources):

    rel_error = |got - ref| / |ref|   for A and B at each depth.

At h = 20 m the BEM result must additionally collapse onto the Ursell (1949)
deep-water closed form (tensorbem.analytic.ursell_cylinder_added_mass), where
heave and sway are identical:

    |A(h=20)/A_Ursell - 1|,  |B(h=20)/B_Ursell - 1|  <= rel_tol.

All quantities <= rel_tol (default 5%) => PASS, else FAIL.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
from tensorbem.analytic import ursell_cylinder_added_mass
from tensorbem.finite_depth_solver import radiation_reference, solve_radiation
from tensorbem.geometry import PanelMesh


def build_mesh(radius: float, submergence: float, panels: int) -> PanelMesh:
    theta = 2.0 * np.pi * np.arange(panels) / panels
    verts = np.column_stack((radius * np.cos(theta), radius * np.sin(theta) - submergence))
    return PanelMesh(verts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka", type=float, default=0.6, help="ka = nu*a (dimensionless wavenumber)")
    p.add_argument("--g", type=float, default=9.80665, help="gravity (m/s^2)")
    p.add_argument("--panels", type=int, default=128, help="panel count")
    p.add_argument("--panel-nodes", type=int, default=8, help="Gauss nodes per panel")
    p.add_argument("--depths", type=float, nargs="+", default=[4.0, 8.0, 20.0], help="water depths h (m)")
    p.add_argument("--radius", type=float, default=1.0, help="cylinder radius a (m)")
    p.add_argument("--sub", type=float, default=2.0, help="submergence f (m)")
    p.add_argument("--rho", type=float, default=1025.0, help="density (kg/m^3)")
    p.add_argument("--mfs-sources", type=int, default=24, help="MFS source count")
    p.add_argument("--rel-tol", type=float, default=0.05, help="pass tolerance (relative)")
    p.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent),
                   help="output directory")
    args = p.parse_args()

    a, f, rho, g = args.radius, args.sub, args.rho, args.g
    nu = args.ka / a                      # wavenumber nu = omega^2/g
    omega = math.sqrt(nu * g)
    print(f"Parameters: ka={args.ka}, a={a}, f={f}, nu={nu:.6f} 1/m, omega={omega:.6f} rad/s")
    print(f"rho={rho}, g={g}, panels={args.panels}, depths={args.depths}")

    # Deep-water collapse target (Ursell 1949, closed form, terms=40)
    A_ursell, B_ursell = ursell_cylinder_added_mass(
        radius=a, submergence=f, omega=omega, density=rho, terms=40
    )
    print(f"Ursell deep-water: A={A_ursell:.4f} kg/m, B={B_ursell:.4f} kg/(m*s)")

    depths = sorted(args.depths)
    h_collapse = max(depths)
    per_depth = {}
    checks = {}

    for h in depths:
        mesh = build_mesh(a, f, args.panels)
        t0 = time.time()
        res, far = solve_radiation(
            mesh, nu, h, "sway", density=rho, panel_nodes=args.panel_nodes
        )
        mfs = radiation_reference(
            mesh, nu, h, "sway", source_count=args.mfs_sources, density=rho
        )
        dt = time.time() - t0

        A_bem, B_bem = float(res.added_mass[0]), float(res.damping[0])
        A_mfs, B_mfs = float(mfs.added_mass[0]), float(mfs.damping[0])
        eA = abs(A_bem - A_mfs) / abs(A_mfs)
        eB = abs(B_bem - B_mfs) / abs(B_mfs)
        checks[f"A_h{h:g}"] = eA
        checks[f"B_h{h:g}"] = eB

        # heave-sway split (physics this case exists to exercise)
        res_h, _ = solve_radiation(
            mesh, nu, h, "heave", density=rho, panel_nodes=args.panel_nodes
        )
        A_heave = float(res_h.added_mass[1])

        entry = {
            "A_bem_kg_per_m": A_bem,
            "B_bem_kg_per_ms": B_bem,
            "A_mfs_kg_per_m": A_mfs,
            "B_mfs_kg_per_ms": B_mfs,
            "rel_error_A": eA,
            "rel_error_B": eB,
            "far_field_damping": float(far),
            "energy_identity_far_over_near": float(far) / B_bem,
            "A_heave_kg_per_m": A_heave,
            "heave_sway_split_A": A_heave / A_bem,
            "relative_residual": float(res.relative_residual),
            "condition_number": float(res.condition_number),
            "solve_time_s": dt,
        }
        if h == h_collapse:
            cA = abs(A_bem / A_ursell - 1.0)
            cB = abs(B_bem / B_ursell - 1.0)
            checks[f"A_collapse_h{h:g}"] = cA
            checks[f"B_collapse_h{h:g}"] = cB
            entry["A_ursell_kg_per_m"] = A_ursell
            entry["B_ursell_kg_per_ms"] = B_ursell
            entry["collapse_error_A"] = cA
            entry["collapse_error_B"] = cB
        per_depth[f"h={h:g}"] = entry
        print(
            f"h={h:5.1f} m  BEM A={A_bem:10.3f} B={B_bem:10.3f} | "
            f"MFS A={A_mfs:10.3f} B={B_mfs:10.3f} | "
            f"err A={eA*100:6.3f}% B={eB*100:6.3f}% | "
            f"far/near={entry['energy_identity_far_over_near']:.4f} | "
            f"A_heave/A_sway={entry['heave_sway_split_A']:.4f} | t={dt:.1f}s"
        )

    # Convergence probe at the shallowest depth (64/128/256 panels)
    conv = {}
    h_probe = min(depths)
    for N in (64, 128, 256):
        mesh = build_mesh(a, f, N)
        res, _ = solve_radiation(mesh, nu, h_probe, "sway", density=rho,
                                 panel_nodes=args.panel_nodes)
        mfs = radiation_reference(mesh, nu, h_probe, "sway",
                                  source_count=args.mfs_sources, density=rho)
        A_bem, A_mfs = float(res.added_mass[0]), float(mfs.added_mass[0])
        conv[f"panels={N}"] = {
            "A_bem": A_bem,
            "A_mfs": A_mfs,
            "rel_error_A": abs(A_bem - A_mfs) / abs(A_mfs),
        }
        print(f"convergence h={h_probe:g}: N={N:3d}  A_bem={A_bem:10.3f}  "
              f"err={abs(A_bem - A_mfs) / abs(A_mfs) * 100:6.3f}%")

    passed = all(v <= args.rel_tol for v in checks.values())
    results = {
        "case": "BEM-FD-CYL-RAD-SWAY",
        "params": {
            "ka": args.ka, "g_m_s2": g, "panels": args.panels,
            "panel_nodes": args.panel_nodes, "depths_m": depths,
            "radius_m": a, "rho_kg_m3": rho, "submergence_m": f,
            "mfs_source_count": args.mfs_sources,
            "nu_1_m": nu, "omega_rad_s": omega,
        },
        "ref": {
            "A_ursell_deep_water_kg_per_m": A_ursell,
            "B_ursell_deep_water_kg_per_ms": B_ursell,
            "source": "tensorbem.analytic.ursell_cylinder_added_mass (terms=40)",
        },
        "per_depth": per_depth,
        "convergence_probe_h4": conv,
        "checks": checks,
        "tolerance": args.rel_tol,
        "pass": bool(passed),
    }
    out = Path(args.out)
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {out / 'results.json'}")
    worst = max(checks.values())
    print(f"VERDICT: {'PASS' if passed else 'FAIL'} "
          f"(worst rel_error={worst*100:.3f}% vs tol={args.rel_tol*100:.1f}%)")


if __name__ == "__main__":
    main()
