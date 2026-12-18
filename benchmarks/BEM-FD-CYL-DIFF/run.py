#!/usr/bin/env python3
"""Run BEM-FD-CYL-DIFF benchmark case (one-click reproduce).

Finite-depth 2-D submerged cylinder diffraction.  Two independent
correctness channels, both absent from the deep-water Dean case:

  1. Haskind reciprocity force.  The exciting (heave) force from the
     *diffraction* BEM solve is compared against the Haskind-Newman
     reciprocity force, which is built only from the *radiation* solution
     plus the incident wave (no diffraction solve).  Agreement to within
     rel_tol is a direct check of the diffraction discretisation.

         rel_error = |Fz_bem - F_haskind| / |F_haskind|  <=  rel_tol (0.05)

  2. R/T energy balance.  For a body that neither absorbs nor transmits
     energy the scattering is unitary, |R|^2 + |T|^2 = 1.  The residual of
     the BEM solve must be below an absolute threshold (1e-6); the MFS
     reference (independent discretisation) achieves machine precision and
     is the cross-check that the machinery can reach that level.

         |eerr_bem| = ||R|^2 + |T|^2 - 1|  <  1e-6

The MFS reference (method of fundamental solutions, point sources inside
the body, collocated at panel centres) shares no discretisation with the
panel method, so it tests the diffraction solve itself rather than only the
reciprocity identity.

References are evaluated at run time (not hand-typed): the Haskind force
from tensorbem.finite_depth_diffraction.haskind_excitation_force and the
energy-balance residual from the conservation law, cross-checked against
tensorbem.finite_depth_diffraction.diffraction_reference.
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
from tensorbem.finite_depth_diffraction import (
    diffraction_reference,
    haskind_excitation_force,
    solve_diffraction_indirect,
)
from tensorbem.finite_depth_solver import solve_radiation_indirect
from tensorbem.geometry import PanelMesh

REL_TOL = 0.05          # force channel: relative error vs Haskind
ENERGY_TOL = 1e-6       # energy channel: absolute residual threshold


def build_mesh(radius: float, submergence: float, panels: int) -> PanelMesh:
    """Circle of given radius centred at (0, -submergence)."""
    theta = 2.0 * np.pi * np.arange(panels) / panels
    verts = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta) - submergence)
    )
    return PanelMesh(verts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka", type=float, default=0.6, help="nu = omega^2/g (1/m)")
    p.add_argument("--depth", type=float, default=4.0, help="water depth h (m)")
    p.add_argument("--radius", type=float, default=1.0, help="cylinder radius a (m)")
    p.add_argument("--sub", type=float, default=2.0, help="submergence f (m)")
    p.add_argument("--A", type=float, default=1.0, help="wave amplitude (m)")
    p.add_argument("--rho", type=float, default=1025.0, help="density (kg/m^3)")
    p.add_argument("--g", type=float, default=9.80665, help="gravity (m/s^2)")
    p.add_argument("--panels", type=int, default=128, help="panel count")
    p.add_argument("--panel-nodes", type=int, default=8, help="Gauss nodes per panel")
    p.add_argument("--mfs-sources", type=int, default=32, help="MFS source count")
    p.add_argument("--out", type=str,
                   default=str(Path(__file__).resolve().parent),
                   help="output directory")
    args = p.parse_args()

    nu, h, a, f = args.ka, args.depth, args.radius, args.sub
    A, rho, g = args.A, args.rho, args.g
    omega = math.sqrt(nu * g)
    k0 = finite_depth_wavenumber(nu, h)

    print(f"Parameters: a={a}, h={h}, f={f}, nu={nu}, A={A}, rho={rho}, g={g}")
    print(f"omega={omega:.6f} rad/s, k0={k0:.6f} 1/m, k0*h={k0*h:.4f}, "
          f"k*a={nu*a:.4f}, k*f={nu*f:.4f}")
    print(f"panels={args.panels}, panel_nodes={args.panel_nodes}, "
          f"mfs_sources={args.mfs_sources}")

    mesh = build_mesh(a, f, args.panels)
    print(f"mesh ok, panels={mesh.panel_count}")

    # --- Channel 1 reference: Haskind reciprocity force (radiation only) ---
    rad = solve_radiation_indirect(
        mesh, nu=nu, depth=h, direction="heave",
        density=rho, panel_nodes=args.panel_nodes,
    )
    F_haskind = haskind_excitation_force(
        mesh, rad, nu=nu, depth=h, amplitude=A, density=rho,
    )
    print(f"radiation cond={rad.condition_number:.3e} "
          f"resid={rad.relative_residual:.3e}")
    print(f"Haskind F = {F_haskind}  |F|={abs(F_haskind):.6f}")

    # --- Got: BEM diffraction solve ---
    bem = solve_diffraction_indirect(
        mesh, nu=nu, depth=h, amplitude=A, density=rho,
        panel_nodes=args.panel_nodes,
    )
    Fz_bem = bem.excitation_force[1]
    Fx_bem = bem.excitation_force[0]
    eerr_bem = bem.energy_balance_error
    R_bem = bem.reflection_coefficient
    T_bem = bem.transmission_coefficient
    print(f"diffraction cond={bem.condition_number:.3e} "
          f"resid={bem.relative_residual:.3e}")
    print(f"BEM Fz={Fz_bem}  |Fz|={abs(Fz_bem):.6f}")
    print(f"BEM Fx={Fx_bem}  |Fx|={abs(Fx_bem):.6f}")
    print(f"BEM |R|={abs(R_bem):.6f} |T|={abs(T_bem):.6f} eerr={eerr_bem:.3e}")

    # --- Cross-check: MFS reference (independent discretisation) ---
    mfs = diffraction_reference(
        mesh, nu=nu, depth=h, amplitude=A,
        source_count=args.mfs_sources, density=rho,
    )
    Fz_mfs = mfs.excitation_force[1]
    eerr_mfs = mfs.energy_balance_error
    print(f"MFS cond={mfs.condition_number:.3e} resid={mfs.relative_residual:.3e}")
    print(f"MFS Fz={Fz_mfs}  |Fz|={abs(Fz_mfs):.6f}")
    print(f"MFS |R|={abs(mfs.reflection_coefficient):.6f} "
          f"|T|={abs(mfs.transmission_coefficient):.6f} eerr={eerr_mfs:.3e}")

    # --- Channel 1: force (BEM vs Haskind) ---
    rel_error_force = abs(Fz_bem - F_haskind) / abs(F_haskind)
    force_pass = bool(rel_error_force <= REL_TOL)

    # --- Channel 2: energy balance residual (BEM) ---
    energy_pass = bool(abs(eerr_bem) < ENERGY_TOL)

    # --- Cross-check: BEM vs MFS (informational) ---
    rel_error_mfs = abs(Fz_bem - Fz_mfs) / abs(Fz_mfs)

    verdict = "PASS" if (force_pass and energy_pass) else "FAIL"
    print(f"\nChannel 1 (force):  rel_error={rel_error_force:.6e} "
          f"({'PASS' if force_pass else 'FAIL'} vs tol={REL_TOL})")
    print(f"Channel 2 (energy): |eerr_bem|={abs(eerr_bem):.6e} "
          f"({'PASS' if energy_pass else 'FAIL'} vs tol={ENERGY_TOL})")
    print(f"[xcheck] BEM vs MFS force rel_error={rel_error_mfs:.6e}")
    print(f"[xcheck] MFS energy residual={eerr_mfs:.6e}")

    out = Path(args.out)
    results = {
        "case": "BEM-FD-CYL-DIFF",
        "params": {
            "radius_m": a, "depth_m": h, "submergence_m": f,
            "nu_1_m": nu, "A_m": A, "rho_kg_m3": rho, "g_m_s2": g,
            "panels": args.panels, "panel_nodes": args.panel_nodes,
            "mfs_source_count": args.mfs_sources,
            "omega_rad_s": omega, "k0_1_m": k0,
            "k_a": nu * a, "k_f": nu * f, "k0_h": k0 * h,
        },
        "got": {
            "Fz_bem_complex": str(Fz_bem),
            "Fz_bem_abs_N": abs(Fz_bem),
            "Fx_bem_complex": str(Fx_bem),
            "Fx_bem_abs_N": abs(Fx_bem),
            "R_bem_complex": str(R_bem),
            "T_bem_complex": str(T_bem),
            "energy_balance_error_bem": eerr_bem,
            "relative_residual_bem": bem.relative_residual,
            "condition_number_bem": bem.condition_number,
        },
        "ref": {
            "F_haskind_complex": str(F_haskind),
            "F_haskind_abs_N": abs(F_haskind),
            "energy_balance_law": 0.0,
            "source": "haskind_excitation_force (radiation only) + unitary scattering",
        },
        "crosscheck_mfs": {
            "Fz_mfs_complex": str(Fz_mfs),
            "Fz_mfs_abs_N": abs(Fz_mfs),
            "R_mfs_abs": abs(mfs.reflection_coefficient),
            "T_mfs_abs": abs(mfs.transmission_coefficient),
            "energy_balance_error_mfs": eerr_mfs,
            "relative_residual_mfs": mfs.relative_residual,
            "condition_number_mfs": mfs.condition_number,
        },
        "rel_error": {
            "force_vs_haskind": rel_error_force,
            "force_vs_mfs": rel_error_mfs,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "energy_tol": ENERGY_TOL,
        },
        "pass": {
            "force": force_pass,
            "energy": energy_pass,
            "overall": verdict == "PASS",
        },
    }
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {out / 'results.json'}")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
