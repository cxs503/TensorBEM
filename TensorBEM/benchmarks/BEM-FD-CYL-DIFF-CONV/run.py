#!/usr/bin/env python3
"""Run BEM-FD-CYL-DIFF-CONV benchmark case (mesh convergence study).

Finite-depth 2-D submerged cylinder diffraction convergence study.
Tests panel mesh convergence of excitation force to MFS reference
and R/T energy balance tightening with refinement.

Parameters:
  ka=0.6, h=4m, a=1m, f=2m, rho=1025, A=1, g=9.80665
  Panel counts: 32, 64, 128, 256
  MFS sources: 32

Channels:
  1. Force convergence: |F_bem - F_mfs| / |F_mfs| <= 0.03 at N=256
  2. Energy balance: |R|^2+|T|^2-1 must tighten with refinement
  3. Convergence rate: order >= 1.0 over 32->256
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorbem.finite_depth_diffraction import (
    diffraction_reference,
    solve_diffraction_indirect,
)
from tensorbem.geometry import PanelMesh

REL_TOL = 0.03          # force channel: relative error vs MFS at N=256
ENERGY_TOL = 1e-6       # energy channel: absolute residual threshold
CONV_RATE_MIN = 1.0     # minimum convergence order


def _to_native(obj):
    """Recursively convert numpy types to native Python types for JSON."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    elif isinstance(obj, (np.bool_, np.bool_)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.complexfloating,)):
        return complex(obj)
    elif isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    return obj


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
    p.add_argument("--panels", nargs="+", type=int, default=[32, 64, 128, 256],
                   help="panel counts to test")
    p.add_argument("--panel-nodes", type=int, default=8, help="Gauss nodes per panel")
    p.add_argument("--mfs-sources", type=int, default=32, help="MFS source count")
    p.add_argument("--out", type=str,
                   default=str(Path(__file__).resolve().parent),
                   help="output directory")
    args = p.parse_args()

    nu, h, a, f = args.ka, args.depth, args.radius, args.sub
    A, rho, g = args.A, args.rho, args.g
    omega = math.sqrt(nu * g)
    k0 = math.sqrt(nu / h * np.tanh(nu * h))  # finite-depth wavenumber approximation

    print(f"Parameters: a={a}, h={h}, f={f}, nu={nu}, A={A}, rho={rho}, g={g}")
    print(f"omega={omega:.6f} rad/s, k0={k0:.6f} 1/m, k0*h={k0*h:.4f}, "
          f"k*a={nu*a:.4f}, k*f={nu*f:.4f}")
    print(f"panels={args.panels}, panel_nodes={args.panel_nodes}, "
          f"mfs_sources={args.mfs_sources}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- MFS reference (independent discretisation, fixed) ---
    print("\n=== MFS Reference ===")
    mfs_mesh = build_mesh(a, f, 64)  # use 64-panel geometry for MFS collocation
    mfs = diffraction_reference(
        mfs_mesh, nu=nu, depth=h, amplitude=A,
        source_count=args.mfs_sources, density=rho,
    )
    Fz_mfs = mfs.excitation_force[1]
    eerr_mfs = mfs.energy_balance_error
    R_mfs = mfs.reflection_coefficient
    T_mfs = mfs.transmission_coefficient
    print(f"MFS cond={mfs.condition_number:.3e} resid={mfs.relative_residual:.3e}")
    print(f"MFS Fz={Fz_mfs}  |Fz|={abs(Fz_mfs):.6f}")
    print(f"MFS |R|={abs(R_mfs):.6f} |T|={abs(T_mfs):.6f} eerr={eerr_mfs:.3e}")

    F_mfs_ref = abs(Fz_mfs)
    print(f"\nMFS reference force |X| = {F_mfs_ref:.6f} N")

    # --- BEM convergence study ---
    print("\n=== BEM Convergence Study ===")
    results_list = []
    for N in args.panels:
        print(f"\n--- N={N} panels ---")
        mesh = build_mesh(a, f, N)
        print(f"mesh ok, panels={mesh.panel_count}")

        # BEM diffraction solve
        bem = solve_diffraction_indirect(
            mesh, nu=nu, depth=h, amplitude=A, density=rho,
            panel_nodes=args.panel_nodes,
        )
        Fz_bem = bem.excitation_force[1]
        eerr_bem = bem.energy_balance_error
        R_bem = bem.reflection_coefficient
        T_bem = bem.transmission_coefficient
        print(f"diffraction cond={bem.condition_number:.3e} "
              f"resid={bem.relative_residual:.3e}")
        print(f"BEM Fz={Fz_bem}  |Fz|={abs(Fz_bem):.6f}")
        print(f"BEM |R|={abs(R_bem):.6f} |T|={abs(T_mfs):.6f} eerr={eerr_bem:.3e}")

        # Force error vs MFS
        rel_error = abs(abs(Fz_bem) - F_mfs_ref) / F_mfs_ref if F_mfs_ref != 0 else 0.0

        results_list.append({
            "panels": N,
            "Fz_bem_complex": str(Fz_bem),
            "Fz_bem_abs_N": abs(Fz_bem),
            "R_bem_abs": abs(R_bem),
            "T_bem_abs": abs(T_bem),
            "energy_balance_error_bem": eerr_bem,
            "relative_residual_bem": bem.relative_residual,
            "condition_number_bem": bem.condition_number,
            "rel_error_vs_mfs": rel_error,
        })
        print(f"rel_error vs MFS: {rel_error:.6e}")

    # --- Convergence rate estimation ---
    print("\n=== Convergence Analysis ===")
    Ns = [r["panels"] for r in results_list]
    errs = [r["rel_error_vs_mfs"] for r in results_list]

    # Estimate order from first and last points
    if len(Ns) >= 2 and errs[0] > 0 and errs[-1] > 0:
        order = math.log(errs[0] / errs[-1]) / math.log(Ns[-1] / Ns[0])
    else:
        order = 0.0

    print(f"Panel counts: {Ns}")
    print(f"Errors: {[f'{e:.6e}' for e in errs]}")
    print(f"Estimated convergence order (32->256): {order:.4f}")

    # --- Verdict ---
    # Channel 1: force at N=256
    N256_result = next((r for r in results_list if r["panels"] == 256), None)
    if N256_result:
        force_pass = bool(N256_result["rel_error_vs_mfs"] <= REL_TOL)
        print(f"\nChannel 1 (force at N=256): rel_error={N256_result['rel_error_vs_mfs']:.6e} "
              f"({'PASS' if force_pass else 'FAIL'} vs tol={REL_TOL})")
    else:
        force_pass = False
        print(f"\nChannel 1 (force at N=256): N=256 not in results -> FAIL")

    # Channel 2: energy balance tightening
    energy_tightens = all(
        results_list[i]["energy_balance_error_bem"] >= results_list[i+1]["energy_balance_error_bem"]
        for i in range(len(results_list)-1)
    )
    energy_tightens = bool(energy_tightens)
    print(f"Channel 2 (energy tightening): {'PASS' if energy_tightens else 'FAIL'}")

    # Channel 3: convergence rate
    conv_pass = bool(order >= CONV_RATE_MIN)
    print(f"Channel 3 (convergence rate): order={order:.4f} "
          f"({'PASS' if conv_pass else 'FAIL'} vs min={CONV_RATE_MIN})")

    overall = bool(force_pass and energy_tightens and conv_pass)
    verdict = "PASS" if overall else "FAIL"
    print(f"\nVERDICT: {verdict}")

    # --- Write results.json ---
    results = {
        "case": "BEM-FD-CYL-DIFF-CONV",
        "params": {
            "radius_m": a, "depth_m": h, "submergence_m": f,
            "nu_1_m": nu, "A_m": A, "rho_kg_m3": rho, "g_m_s2": g,
            "panel_counts": Ns, "panel_nodes": args.panel_nodes,
            "mfs_source_count": args.mfs_sources,
            "omega_rad_s": omega, "k0_1_m": k0,
            "k_a": nu * a, "k_f": nu * f, "k0_h": k0 * h,
        },
        "ref": {
            "F_mfs_abs_N": F_mfs_ref,
            "R_mfs_abs": abs(R_mfs),
            "T_mfs_abs": abs(T_mfs),
            "energy_balance_error_mfs": eerr_mfs,
            "source": "diffraction_reference (MFS, 32 sources)",
        },
        "convergence": {
            "panel_counts": Ns,
            "errors_vs_mfs": errs,
            "estimated_order": order,
        },
        "results": results_list,
        "tolerance": {
            "rel_tol": REL_TOL,
            "energy_tol": ENERGY_TOL,
            "min_convergence_order": CONV_RATE_MIN,
        },
        "pass": {
            "force_at_256": force_pass,
            "energy_tightens": energy_tightens,
            "convergence_rate": conv_pass,
            "overall": overall,
        },
    }
    with open(out / "results.json", "w") as fh:
        json.dump(_to_native(results), fh, indent=2)
    print(f"\nresults written to {out / 'results.json'}")

    # --- Write verdict.json ---
    verdict_data = {
        "mission_id": 32938,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "F_mfs_abs_N": F_mfs_ref,
            "energy_balance_law": 0.0,
            "source": "diffraction_reference (MFS, 32 sources)",
        },
        "got": {
            "results": results_list,
            "convergence_order": order,
        },
        "rel_error": {
            "force_at_256": N256_result["rel_error_vs_mfs"] if N256_result else None,
            "convergence_order": order,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "min_convergence_order": CONV_RATE_MIN,
        },
        "pass": {
            "force_at_256": force_pass,
            "energy_tightens": energy_tightens,
            "convergence_rate": conv_pass,
            "overall": overall,
        },
        "repro_cmd": f"PYTHONPATH=src python3 benchmarks/BEM-FD-CYL-DIFF-CONV/run.py --ka {nu} --depth {h} --panels {' '.join(map(str, Ns))}",
        "artifacts": [
            "benchmarks/BEM-FD-CYL-DIFF-CONV/case.json",
            "benchmarks/BEM-FD-CYL-DIFF-CONV/run.py",
            "benchmarks/BEM-FD-CYL-DIFF-CONV/results.json",
            "benchmarks/BEM-FD-CYL-DIFF-CONV/verdict.json",
        ],
        "notes": (
            f"Finite-depth 2-D submerged cylinder diffraction convergence study. "
            f"ka={nu}, h={h}m, a={a}m, f={f}m. "
            f"Panel counts: {Ns}. MFS reference: |F|={F_mfs_ref:.6f} N. "
            f"Convergence order: {order:.4f}. "
            f"Force at N=256: {N256_result['rel_error_vs_mfs']:.6e} "
            f"({'PASS' if force_pass else 'FAIL'} vs tol={REL_TOL}). "
            f"Energy tightening: {'PASS' if energy_tightens else 'FAIL'}. "
            f"Convergence rate: {'PASS' if conv_pass else 'FAIL'} (min={CONV_RATE_MIN})."
        ),
    }
    with open(out / "verdict.json", "w") as fh:
        json.dump(_to_native(verdict_data), fh, indent=2)
    print(f"verdict written to {out / 'verdict.json'}")

    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
