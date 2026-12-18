#!/usr/bin/env python3
"""Run BEM-FD-MF-MOMENT benchmark case (one-click reproduce).

Finite-depth MacCamy-Fuchs bottom-mounted vertical cylinder: seabed
overturning moment M_z about (0, 0, -h) in monochromatic beam waves,
compared against the MacCamy & Fuchs (1954) closed form

    M_z = (4*rho*g*A/k**3) * (k*h*tanh(k*h) + sech(k*h) - 1) / H_1^{(1)'}(k*a)

evaluated in-repo by ``tensorbem.analytic.maccamy_fuchs_diffraction``
(Bessel/Hankel, machine precision).

Solver: ``tensorbem.helmholtz.solve_vertical_cylinder_diffraction`` --
2-D exterior Helmholtz BEM (Schenck CHIEF auto) with the exact vertical
eigenmode separation ``cosh(k*(z+h))/cosh(k*h)``.  For a bottom-mounted
vertical cylinder of uniform cross-section this separation is exact
(MacCamy & Fuchs 1954), so no full 3-D Kelvin solve is required.

Time convention: ``exp(-i*omega*t)``, incident elevation
``eta_I = Re(A * exp(i*(k*x - omega*t)))``.
"""

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorbem.analytic import maccamy_fuchs_diffraction  # noqa: E402
from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.helmholtz import solve_vertical_cylinder_diffraction  # noqa: E402

MISSION_ID = 32842
ROUND = 1
REL_TOL = 0.05


def solve_one(ka: float, radius: float, depth: float, panels: int,
              amplitude: float, density: float, gravity: float) -> dict:
    """Solve one (ka, depth) case and compare moment/force to closed form."""
    mesh = regular_polygon(int(panels), radius=radius)
    solved = solve_vertical_cylinder_diffraction(
        mesh,
        ka / radius,
        depth=depth,
        amplitude=amplitude,
        density=density,
        gravity=gravity,
        chief_points="auto",
    )
    exact = maccamy_fuchs_diffraction(
        ka, radius=radius, depth=depth, amplitude=amplitude,
        density=density, gravity=gravity,
    )
    m_z = complex(solved.moment_about_seabed[1])
    m_ref = complex(exact["moment_about_seabed"])
    f_x = complex(solved.force[0])
    f_ref = complex(exact["force_x"])
    return {
        "depth_over_a": depth / radius,
        "depth_m": depth,
        "panels": int(panels),
        "M_z_complex": f"{m_z:.10e}",
        "M_z_abs_Nm": abs(m_z),
        "M_z_ref_abs_Nm": abs(m_ref),
        "M_z_rel_error": abs(m_z - m_ref) / abs(m_ref),
        "F_x_complex": f"{f_x:.10e}",
        "F_x_abs_N": abs(f_x),
        "F_x_ref_abs_N": abs(f_ref),
        "F_x_rel_error": abs(f_x - f_ref) / abs(f_ref),
        "condition_number": float(solved.helmholtz.condition_number),
        "boundary_relative_residual": float(solved.helmholtz.boundary_relative_residual),
        "chief_relative_residual": float(solved.helmholtz.chief_relative_residual),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka", type=float, default=1.0)
    p.add_argument("--panels", type=int, default=128)
    p.add_argument("--depths", type=float, nargs="+", default=[1.0, 2.0, 5.0],
                   help="water depths h (m); radius is 1 m so h/a = h")
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--amplitude", type=float, default=1.0)
    p.add_argument("--rho", type=float, default=1025.0)
    p.add_argument("--g", type=float, default=9.80665)
    p.add_argument("--conv-panels", type=int, nargs="+", default=[16, 32, 64, 128],
                   help="panel counts for the mesh-convergence study (at the first depth)")
    p.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent))
    args = p.parse_args()

    print(f"Parameters: ka={args.ka}, radius={args.radius} m, A={args.amplitude} m, "
          f"rho={args.rho} kg/m^3, g={args.g} m/s^2")

    # --- main comparison: |M_z| at each requested depth -------------------
    rows = []
    for h in args.depths:
        row = solve_one(args.ka, args.radius, h, args.panels,
                        args.amplitude, args.rho, args.g)
        rows.append(row)
        ok = "OK " if row["M_z_rel_error"] <= REL_TOL else "BAD"
        print(f"[{ok}] h/a={row['depth_over_a']:.1f}: |M_z| = {row['M_z_abs_Nm']:.4f} N*m "
              f"(ref {row['M_z_ref_abs_Nm']:.4f}), rel_err = {row['M_z_rel_error']:.3e} "
              f"({row['M_z_rel_error']*100:.4f}%)")
        print(f"      |F_x| = {row['F_x_abs_N']:.4f} N (ref {row['F_x_ref_abs_N']:.4f}), "
              f"rel_err = {row['F_x_rel_error']:.3e}")

    max_m_err = max(r["M_z_rel_error"] for r in rows)
    verdict = "PASS" if max_m_err <= REL_TOL else "FAIL"

    # --- mesh convergence at the shallowest (hardest) depth ---------------
    conv = []
    for n in args.conv_panels:
        row = solve_one(args.ka, args.radius, args.depths[0], n,
                        args.amplitude, args.rho, args.g)
        conv.append({
            "panels": int(n),
            "M_z_abs_Nm": row["M_z_abs_Nm"],
            "M_z_rel_error": row["M_z_rel_error"],
            "F_x_rel_error": row["F_x_rel_error"],
            "condition_number": row["condition_number"],
        })
        print(f"[conv] h/a={args.depths[0]/args.radius:.1f}, panels={n}: "
              f"|M_z| rel_err = {row['M_z_rel_error']:.3e}, "
              f"|F_x| rel_err = {row['F_x_rel_error']:.3e}")

    out = Path(args.out)
    results = {
        "case": "BEM-FD-MF-MOMENT",
        "params": {
            "ka": args.ka, "radius_m": args.radius, "amplitude_m": args.amplitude,
            "rho_kg_m3": args.rho, "g_m_s2": args.g, "panels": args.panels,
            "depths_m": list(args.depths),
            "time_convention": "exp(-i*omega*t), eta_I = Re(A exp(i(k x - omega t)))",
            "solver": "tensorbem.helmholtz.solve_vertical_cylinder_diffraction "
                      "(2-D Helmholtz BEM + CHIEF auto + exact vertical separation)",
        },
        "rows": rows,
        "convergence": conv,
        "max_M_z_rel_error": max_m_err,
        "tolerance": REL_TOL,
        "verdict": verdict,
    }
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "quantity": "seabed overturning moment |M_z| (N*m per unit wave amplitude)",
            "unit": "N*m",
            "values": {f"h/a={r['depth_over_a']:.1f}": r["M_z_ref_abs_Nm"] for r in rows},
            "source": "MacCamy & Fuchs (1954) closed form, in-repo "
                      "tensorbem.analytic.maccamy_fuchs_diffraction (Bessel/Hankel, "
                      "machine precision); design reference values verified to 4 "
                      "significant figures before running",
        },
        "got": {
            "quantity": "seabed overturning moment |M_z| from BEM panel solution",
            "unit": "N*m",
            "values": {f"h/a={r['depth_over_a']:.1f}": r["M_z_abs_Nm"] for r in rows},
            "panels": args.panels,
            "condition_numbers": {f"h/a={r['depth_over_a']:.1f}": r["condition_number"]
                                  for r in rows},
        },
        "rel_error": {
            **{f"h/a={r['depth_over_a']:.1f}": r["M_z_rel_error"] for r in rows},
            "max": max_m_err,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of |M_z| (BEM panel moment vs closed form) "
                        "across h/a in {1.0, 2.0, 5.0}",
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-FD-MF-MOMENT/run.py "
                     "--ka 1.0 --panels 128 --depths 1.0 2.0 5.0",
        "artifacts": [
            "benchmarks/BEM-FD-MF-MOMENT/results.json",
            "benchmarks/BEM-FD-MF-MOMENT/case.json",
            "benchmarks/BEM-FD-MF-MOMENT/run.py",
        ],
        "notes": "",
    }
    with open(out / "verdict.json", "w") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(f"\nresults written to {out / 'results.json'}")
    print(f"verdict written to {out / 'verdict.json'}")
    print(f"VERDICT: {verdict} (max |M_z| rel_error = {max_m_err*100:.4f}% vs tol "
          f"{REL_TOL*100:.0f}%)")


if __name__ == "__main__":
    main()
