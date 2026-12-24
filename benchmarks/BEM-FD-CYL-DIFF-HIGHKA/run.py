#!/usr/bin/env python3
"""Run BEM-FD-CYL-DIFF-HIGHKA benchmark case (one-click reproduce).

Finite-depth 2-D submerged cylinder diffraction at higher wavenumber
(ka = 1.0 and 1.5) than the existing BEM-FD-CYL-DIFF case (ka = 0.6).
Cylinder a = 1 m, axis at f = 2 m, water depth h = 4 m, 256 flat panels.

Three independent correctness channels:

  1. BEM vs MFS reference force.  The diffraction BEM solve is compared
     against the method-of-fundamental-solutions reference
     (tensorbem.finite_depth_diffraction.diffraction_reference), which
     shares no discretisation with the panel method (point sources inside
     the body, collocated at panel centres, least-squares fit).

         rel_error = |F_bem - F_mfs| / |F_mfs|  <=  rel_tol (0.02)

     for both Fx and Fz, at every ka.

  2. Haskind reciprocity channel.  The exciting force from the *diffraction*
     BEM solve is compared against the Haskind-Newman reciprocity force
     built only from the *radiation* solution plus the incident wave (no
     diffraction solve):

         rel_error = |Fz_bem - Fz_haskind| / |Fz_haskind|  <=  rel_tol

  3. R/T energy balance.  For a passive body the scattering is unitary,
     |R|^2 + |T|^2 = 1; the BEM residual must stay below 1e-6.

All references are evaluated at run time (zero hand-copy): the MFS
reference and the Haskind force come from in-repo functions.  The
design-time values recorded in case.json are cross-checked against the
runtime values and reported in results.json.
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

REL_TOL = 0.02          # force channels: relative error threshold
ENERGY_TOL = 1e-6       # energy channel: absolute residual threshold

# Design-time reference values from the case spec (case.json), used only as
# a cross-check of the runtime-computed references (zero hand-copy rule).
DESIGN_REF = {
    1.0: {
        "Fx_mfs_abs": 7244.01,
        "Fz_mfs_abs": 7636.65,
        "Fz_haskind_abs": 7669.93,
    },
    1.5: {
        "Fx_mfs_abs": 3810.23,
        "Fz_mfs_abs": 4077.03,
    },
}


def build_mesh(radius: float, submergence: float, panels: int) -> PanelMesh:
    """Circle of given radius centred at (0, -submergence)."""
    theta = 2.0 * np.pi * np.arange(panels) / panels
    verts = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta) - submergence)
    )
    return PanelMesh(verts)


def cplx(z: complex) -> dict:
    return {"re": float(z.real), "im": float(z.imag), "abs": float(abs(z))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka", type=float, nargs="+", default=[1.0, 1.5],
                   help="nu = omega^2/g (1/m), one or more")
    p.add_argument("--depth", type=float, default=4.0, help="water depth h (m)")
    p.add_argument("--radius", type=float, default=1.0, help="cylinder radius a (m)")
    p.add_argument("--sub", type=float, default=2.0, help="submergence f (m)")
    p.add_argument("--A", type=float, default=1.0, help="wave amplitude (m)")
    p.add_argument("--rho", type=float, default=1025.0, help="density (kg/m^3)")
    p.add_argument("--g", type=float, default=9.80665, help="gravity (m/s^2)")
    p.add_argument("--panels", type=int, default=256, help="panel count")
    p.add_argument("--panel-nodes", type=int, default=8, help="Gauss nodes per panel")
    p.add_argument("--mfs-sources", type=int, default=32, help="MFS source count")
    p.add_argument("--json", dest="json_out", type=str, default="results.json",
                   help="output file (relative to this directory)")
    args = p.parse_args()

    h, a, f = args.depth, args.radius, args.sub
    A, rho, g = args.A, args.rho, args.g

    per_ka = {}
    worst_force_err = 0.0
    worst_haskind_err = 0.0
    worst_energy = 0.0
    all_pass = True

    for nu in args.ka:
        omega = math.sqrt(nu * g)
        k0 = finite_depth_wavenumber(nu, h)
        print(f"\n=== ka={nu}: omega={omega:.6f} rad/s, k0={k0:.6f} 1/m, "
              f"k0*h={k0*h:.4f}, k*a={nu*a:.4f}, k*f={nu*f:.4f} ===")

        mesh = build_mesh(a, f, args.panels)
        print(f"mesh ok, panels={mesh.panel_count}")

        # --- Reference 1: MFS (independent discretisation) ---
        mfs = diffraction_reference(
            mesh, nu=nu, depth=h, amplitude=A,
            source_count=args.mfs_sources, density=rho,
        )
        Fx_mfs, Fz_mfs = mfs.excitation_force
        print(f"MFS cond={mfs.condition_number:.3e} resid={mfs.relative_residual:.3e}")
        print(f"MFS Fx={Fx_mfs} |Fx|={abs(Fx_mfs):.4f}")
        print(f"MFS Fz={Fz_mfs} |Fz|={abs(Fz_mfs):.4f}")
        print(f"MFS |R|={abs(mfs.reflection_coefficient):.6f} "
              f"|T|={abs(mfs.transmission_coefficient):.6f} "
              f"eerr={mfs.energy_balance_error:.3e}")

        # --- Reference 2: Haskind reciprocity (radiation only) ---
        rad = solve_radiation_indirect(
            mesh, nu=nu, depth=h, direction="heave",
            density=rho, panel_nodes=args.panel_nodes,
        )
        Fz_haskind = haskind_excitation_force(
            mesh, rad, nu=nu, depth=h, amplitude=A, density=rho,
        )
        print(f"radiation cond={rad.condition_number:.3e} "
              f"resid={rad.relative_residual:.3e}")
        print(f"Haskind Fz={Fz_haskind} |Fz|={abs(Fz_haskind):.4f}")

        # --- Got: BEM diffraction solve ---
        bem = solve_diffraction_indirect(
            mesh, nu=nu, depth=h, amplitude=A, density=rho,
            panel_nodes=args.panel_nodes,
        )
        Fx_bem, Fz_bem = bem.excitation_force
        eerr_bem = bem.energy_balance_error
        R_bem, T_bem = bem.reflection_coefficient, bem.transmission_coefficient
        print(f"diffraction cond={bem.condition_number:.3e} "
              f"resid={bem.relative_residual:.3e}")
        print(f"BEM Fx={Fx_bem} |Fx|={abs(Fx_bem):.4f}")
        print(f"BEM Fz={Fz_bem} |Fz|={abs(Fz_bem):.4f}")
        print(f"BEM |R|={abs(R_bem):.6f} |T|={abs(T_bem):.6f} eerr={eerr_bem:.3e}")

        # --- Channel 1: BEM vs MFS (both components) ---
        err_fx = abs(Fx_bem - Fx_mfs) / abs(Fx_mfs)
        err_fz = abs(Fz_bem - Fz_mfs) / abs(Fz_mfs)
        # --- Channel 2: BEM vs Haskind (Fz) ---
        err_haskind = abs(Fz_bem - Fz_haskind) / abs(Fz_haskind)
        # --- Channel 3: energy balance residual ---
        energy_ok = abs(eerr_bem) < ENERGY_TOL

        force_ok = bool(err_fx <= REL_TOL and err_fz <= REL_TOL)
        haskind_ok = bool(err_haskind <= REL_TOL)
        ka_pass = bool(force_ok and haskind_ok and energy_ok)
        all_pass = all_pass and ka_pass
        worst_force_err = max(worst_force_err, err_fx, err_fz)
        worst_haskind_err = max(worst_haskind_err, err_haskind)
        worst_energy = max(worst_energy, abs(eerr_bem))

        # --- Cross-check runtime refs against design-time spec values ---
        design = DESIGN_REF.get(nu, {})
        xcheck = {}
        for key, got in (
            ("Fx_mfs_abs", abs(Fx_mfs)),
            ("Fz_mfs_abs", abs(Fz_mfs)),
            ("Fz_haskind_abs", abs(Fz_haskind)),
        ):
            if key in design:
                xcheck[key] = {
                    "design": design[key],
                    "runtime": got,
                    "rel_diff": abs(got - design[key]) / design[key],
                }

        print(f"\nChannel 1 (BEM vs MFS):  err_Fx={err_fx:.6e} err_Fz={err_fz:.6e} "
              f"({'PASS' if force_ok else 'FAIL'} vs tol={REL_TOL})")
        print(f"Channel 2 (BEM vs Haskind): err_Fz={err_haskind:.6e} "
              f"({'PASS' if haskind_ok else 'FAIL'} vs tol={REL_TOL})")
        print(f"Channel 3 (energy): |eerr_bem|={abs(eerr_bem):.6e} "
              f"({'PASS' if energy_ok else 'FAIL'} vs tol={ENERGY_TOL})")
        for key, v in xcheck.items():
            print(f"[xcheck] {key}: design={v['design']:.4f} runtime={v['runtime']:.4f} "
                  f"rel_diff={v['rel_diff']:.3e}")

        # Field data for the report figures (no re-solve needed).
        np.savez(
            Path(__file__).resolve().parent / f"field_ka{nu}.npz",
            vertices=mesh.vertices,
            bem_density=bem.source_density,
            mfs_strengths=mfs.source_density,
        )

        per_ka[f"ka_{nu}"] = {
            "params": {
                "nu_1_m": nu, "omega_rad_s": omega, "k0_1_m": k0,
                "k_a": nu * a, "k_f": nu * f, "k0_h": k0 * h,
            },
            "got_bem": {
                "Fx": cplx(Fx_bem), "Fz": cplx(Fz_bem),
                "R": cplx(R_bem), "T": cplx(T_bem),
                "energy_balance_error": float(eerr_bem),
                "relative_residual": float(bem.relative_residual),
                "condition_number": float(bem.condition_number),
            },
            "ref_mfs": {
                "Fx": cplx(Fx_mfs), "Fz": cplx(Fz_mfs),
                "R": cplx(mfs.reflection_coefficient),
                "T": cplx(mfs.transmission_coefficient),
                "energy_balance_error": float(mfs.energy_balance_error),
                "relative_residual": float(mfs.relative_residual),
                "condition_number": float(mfs.condition_number),
                "source": "tensorbem.finite_depth_diffraction.diffraction_reference "
                          "(MFS, 32 sources, runtime)",
            },
            "ref_haskind": {
                "Fz": cplx(Fz_haskind),
                "source": "tensorbem.finite_depth_diffraction.haskind_excitation_force "
                          "(radiation solve, runtime)",
            },
            "rel_error": {
                "Fx_bem_vs_mfs": float(err_fx),
                "Fz_bem_vs_mfs": float(err_fz),
                "Fz_bem_vs_haskind": float(err_haskind),
            },
            "pass": {
                "force_bem_vs_mfs": force_ok,
                "haskind": haskind_ok,
                "energy": energy_ok,
                "overall": ka_pass,
            },
            "design_ref_crosscheck": xcheck,
        }

    verdict = "PASS" if all_pass else "FAIL"
    results = {
        "case": "BEM-FD-CYL-DIFF-HIGHKA",
        "params": {
            "radius_m": a, "depth_m": h, "submergence_m": f,
            "A_m": A, "rho_kg_m3": rho, "g_m_s2": g,
            "panels": args.panels, "panel_nodes": args.panel_nodes,
            "mfs_source_count": args.mfs_sources,
            "ka_list": list(args.ka),
        },
        "per_ka": per_ka,
        "worst": {
            "force_bem_vs_mfs": float(worst_force_err),
            "haskind_bem_vs_haskind": float(worst_haskind_err),
            "energy_balance_residual": float(worst_energy),
        },
        "tolerance": {"rel_tol": REL_TOL, "energy_tol": ENERGY_TOL},
        "verdict": verdict,
    }
    out = Path(__file__).resolve().parent / args.json_out
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {out}")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
