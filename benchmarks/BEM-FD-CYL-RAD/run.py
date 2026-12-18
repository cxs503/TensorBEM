#!/usr/bin/env python3
"""Run the BEM-FD-CYL-RAD benchmark case (one-click reproduce).

Finite-depth 2-D submerged cylinder heave radiation: added mass A and
damping B of a fully submerged circular cylinder (radius a = 1 m, axis at
submergence f = 2 m) in water of constant depth h, at ka = 0.6.

Two independent reference routes are used, per the case design:

1. **MFS cross-check at every depth** - the panel BEM
   (:func:`tensorbem.finite_depth_solver.solve_radiation`) is compared
   against the method-of-fundamental-solutions reference
   (:func:`tensorbem.finite_depth_solver.radiation_reference`), an
   independent discretisation of the same finite-depth kernel (point
   sources inside the body, no panels, no singular quadrature).
2. **Deep-water collapse** - as h grows the finite-depth coefficients must
   approach Ursell's (1949) closed-form deep-water values
   (:func:`tensorbem.analytic.ursell_cylinder_added_mass`, multipole
   expansion, terms = 40).  The collapse is evaluated at h = 20 m.

Gate: every relative error below must be <= rel_tol (default 0.05) for a
PASS verdict.  The verdict is written to ``verdict.json`` next to this
script; all numbers are written to ``results.json`` (zero hand-copy).

Usage::

    PYTHONPATH=src python3 benchmarks/BEM-FD-CYL-RAD/run.py \
        --ka 0.6 --depths 4.0 8.0 20.0 --panels 128
"""

from __future__ import annotations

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

HEAVE_INDEX = 1  # force vector is (Fx, Fz); heave is the z component


def circle_mesh(panel_count: int, radius: float, submergence: float) -> PanelMesh:
    """Equally spaced straight panels on a circle centred at (0, -f)."""
    if panel_count < 8:
        raise ValueError("panel_count must be at least 8")
    theta = 2.0 * np.pi * np.arange(panel_count) / panel_count
    return PanelMesh(
        np.column_stack((radius * np.cos(theta), radius * np.sin(theta) - submergence))
    )


def solve_one(
    panel_count: int,
    radius: float,
    submergence: float,
    nu: float,
    depth: float,
    density: float,
    gravity: float,
    mfs_sources: int,
) -> dict:
    """One depth: panel BEM (heave) + MFS reference, plus diagnostics."""
    mesh = circle_mesh(panel_count, radius, submergence)
    result, far = solve_radiation(
        mesh, nu, depth, "heave", density=density, gravity=gravity
    )
    mfs = radiation_reference(
        mesh, nu, depth, "heave", source_count=mfs_sources, density=density,
        gravity=gravity,
    )
    a_bem = float(result.added_mass[HEAVE_INDEX])
    b_bem = float(result.damping[HEAVE_INDEX])
    a_mfs = float(mfs.added_mass[HEAVE_INDEX])
    b_mfs = float(mfs.damping[HEAVE_INDEX])
    return {
        "depth_m": float(depth),
        "panels": int(panel_count),
        "bem_added_mass": a_bem,
        "bem_damping": b_bem,
        "bem_far_field_damping": float(far),
        "far_over_near": float(far / b_bem) if b_bem else float("nan"),
        "mfs_added_mass": a_mfs,
        "mfs_damping": b_mfs,
        "mfs_sources": int(mfs_sources),
        "condition_number": float(result.condition_number),
        "relative_residual": float(result.relative_residual),
        "mfs_condition_number": float(mfs.condition_number),
        "mfs_relative_residual": float(mfs.relative_residual),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka", type=float, default=0.6, help="ka (dimensionless)")
    p.add_argument("--depths", type=float, nargs="+", default=[4.0, 8.0, 20.0],
                   help="water depths h (m)")
    p.add_argument("--panels", type=int, default=128, help="panel count")
    p.add_argument("--radius", type=float, default=1.0, help="cylinder radius (m)")
    p.add_argument("--submergence", type=float, default=2.0,
                   help="axis submergence f (m)")
    p.add_argument("--rho", type=float, default=1025.0, help="density (kg/m^3)")
    p.add_argument("--g", type=float, default=9.80665, help="gravity (m/s^2)")
    p.add_argument("--mfs-sources", type=int, default=24,
                   help="MFS point-source count")
    p.add_argument("--rel-tol", type=float, default=0.05,
                   help="relative-error gate")
    p.add_argument("--refine-panels", type=int, nargs="+", default=[32, 64, 128],
                   help="panel counts for the convergence ladder")
    p.add_argument("--refine-depths", type=float, nargs="+", default=[4.0, 20.0],
                   help="depths for the convergence ladder")
    p.add_argument("--out", type=str,
                   default=str(Path(__file__).resolve().parent),
                   help="output directory")
    p.add_argument("--no-field", action="store_true",
                   help="skip the radiated-potential field figure")
    p.add_argument("--field-only", action="store_true",
                   help="only (re)generate the field figure, skip the sweep")
    args = p.parse_args()

    a, f, rho, g = args.radius, args.submergence, args.rho, args.g
    nu = args.ka / a
    omega = math.sqrt(nu * g)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.field_only:
        path = _write_field_figure(out, a, f, nu, args.ka, min(args.depths))
        print(f"wrote {path}")
        return

    print(f"case BEM-FD-CYL-RAD: a={a} f={f} ka={args.ka} nu={nu:.6f} 1/m "
          f"omega={omega:.6f} rad/s rho={rho} g={g}")

    # --- reference route 1: Ursell closed form (deep water) -----------------
    ursell_a, ursell_b = ursell_cylinder_added_mass(
        radius=a, submergence=f, omega=omega, density=rho, gravity=g, terms=40
    )
    print(f"Ursell deep water: A={ursell_a:.4f} kg/m  B={ursell_b:.4f} kg/(m s)")

    # --- main sweep: BEM vs MFS at every depth -------------------------------
    started = time.time()
    sweep = []
    for h in args.depths:
        case = solve_one(args.panels, a, f, nu, h, rho, g, args.mfs_sources)
        sweep.append(case)
        print(f"h={h:5.1f} m  BEM A={case['bem_added_mass']:9.3f} "
              f"B={case['bem_damping']:9.3f} (far/near={case['far_over_near']:.4f})"
              f"  MFS A={case['mfs_added_mass']:9.3f} B={case['mfs_damping']:9.3f}")

    # --- gate: BEM vs MFS at each depth + deep-water collapse at h=20 -------
    rel_error: dict[str, float] = {}
    for case in sweep:
        tag = f"h{case['depth_m']:g}"
        rel_error[f"A_{tag}_vs_mfs"] = (
            abs(case["bem_added_mass"] - case["mfs_added_mass"])
            / abs(case["mfs_added_mass"])
        )
        rel_error[f"B_{tag}_vs_mfs"] = (
            abs(case["bem_damping"] - case["mfs_damping"])
            / abs(case["mfs_damping"])
        )
    collapse = max(sweep, key=lambda c: c["depth_m"])  # deepest = collapse check
    rel_error["A_collapse_h20_vs_ursell"] = abs(
        collapse["bem_added_mass"] / ursell_a - 1.0
    )
    rel_error["B_collapse_h20_vs_ursell"] = abs(
        collapse["bem_damping"] / ursell_b - 1.0
    )
    verdict = "PASS" if all(v <= args.rel_tol for v in rel_error.values()) else "FAIL"
    for key, value in rel_error.items():
        mark = "ok " if value <= args.rel_tol else "FAIL"
        print(f"[{mark}] {key} = {value:.4%}")

    # --- convergence ladder (BEM only, for the report) ----------------------
    refinement = []
    for h in args.refine_depths:
        for n in args.refine_panels:
            case = solve_one(n, a, f, nu, h, rho, g, args.mfs_sources)
            refinement.append(case)
            print(f"refine h={h:5.1f} N={n:4d}  A={case['bem_added_mass']:9.3f} "
                  f"B={case['bem_damping']:9.3f}")

    # --- figures -------------------------------------------------------------
    figures = _write_figures(out, sweep, refinement, ursell_a, ursell_b,
                              a, f, nu, args.ka, field=not args.no_field)

    # --- results.json (zero hand-copy source of every reported number) ------
    results = {
        "case": "BEM-FD-CYL-RAD",
        "params": {
            "ka": args.ka, "nu_1_m": nu, "omega_rad_s": omega,
            "radius_m": a, "submergence_m": f, "rho_kg_m3": rho,
            "g_m_s2": g, "panels": args.panels,
            "depths_m": [float(h) for h in args.depths],
            "mfs_source_count": args.mfs_sources,
        },
        "ref": {
            "ursell_added_mass": ursell_a,
            "ursell_damping": ursell_b,
            "ursell_source": "tensorbem.analytic.ursell_cylinder_added_mass "
                             "(terms=40), verified against design values "
                             "2545.167 / 2718.154",
            "mfs": {
                f"h{c['depth_m']:g}": {
                    "added_mass": c["mfs_added_mass"],
                    "damping": c["mfs_damping"],
                }
                for c in sweep
            },
            "design_probe_h4_bem64": {
                "added_mass": 3508.215, "damping": 2816.279,
                "far_field_damping": 2846.025,
                "note": "design-time probe from the m2388 depth sweep "
                        "(docs/finite_depth_radiation.md), recorded for the record",
            },
        },
        "got": {
            f"h{c['depth_m']:g}": {
                "added_mass": c["bem_added_mass"],
                "damping": c["bem_damping"],
                "far_field_damping": c["bem_far_field_damping"],
                "far_over_near": c["far_over_near"],
                "condition_number": c["condition_number"],
                "relative_residual": c["relative_residual"],
            }
            for c in sweep
        },
        "rel_error": rel_error,
        "tolerance": {"rel_tol": args.rel_tol},
        "verdict": verdict,
        "refinement": refinement,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # --- verdict.json ---------------------------------------------------------
    verdict_payload = {
        "mission_id": 32851,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "mfs_added_mass": {f"h{c['depth_m']:g}": c["mfs_added_mass"] for c in sweep},
            "mfs_damping": {f"h{c['depth_m']:g}": c["mfs_damping"] for c in sweep},
            "ursell_added_mass": ursell_a,
            "ursell_damping": ursell_b,
            "source": "MFS: tensorbem.finite_depth_solver.radiation_reference "
                      "(24 point sources, independent discretisation); "
                      "Ursell: tensorbem.analytic.ursell_cylinder_added_mass "
                      "(terms=40)",
        },
        "got": {
            "bem_added_mass": {f"h{c['depth_m']:g}": c["bem_added_mass"] for c in sweep},
            "bem_damping": {f"h{c['depth_m']:g}": c["bem_damping"] for c in sweep},
            "far_over_near": {f"h{c['depth_m']:g}": c["far_over_near"] for c in sweep},
            "panels": args.panels,
        },
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": args.rel_tol,
            "quantity": "relative error of BEM heave A and B vs MFS reference at "
                        "each depth; deep-water collapse: |A(h=20)/A_Ursell - 1| "
                        "and |B(h=20)/B_Ursell - 1|",
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-FD-CYL-RAD/run.py "
                     "--ka 0.6 --depths 4.0 8.0 20.0 --panels 128",
        "artifacts": [
            "benchmarks/BEM-FD-CYL-RAD/results.json",
            "benchmarks/BEM-FD-CYL-RAD/case.json",
            "benchmarks/BEM-FD-CYL-RAD/run.py",
        ] + [f"benchmarks/BEM-FD-CYL-RAD/figures/{Path(x).name}" for x in figures],
        "notes": "",
    }
    (out / "verdict.json").write_text(json.dumps(verdict_payload, indent=2) + "\n")
    print(f"\nverdict: {verdict}  (elapsed {results['elapsed_seconds']} s)")
    print(f"wrote {out / 'results.json'} and {out / 'verdict.json'}")


def _write_figures(
    out: Path,
    sweep: list[dict],
    refinement: list[dict],
    ursell_a: float,
    ursell_b: float,
    radius: float,
    submergence: float,
    nu: float,
    ka: float,
    field: bool = True,
) -> list[str]:
    """Depth sweep, panel convergence and a radiated-potential field map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. depth sweep: BEM vs MFS vs Ursell asymptote
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    depths = [c["depth_m"] for c in sweep]
    for axis, key_bem, key_mfs, key_u, label in (
        (axes[0], "bem_added_mass", "mfs_added_mass", ursell_a,
         r"added mass $A$ [kg/m]"),
        (axes[1], "bem_damping", "mfs_damping", ursell_b,
         r"damping $B$ [kg/(m s)]"),
    ):
        axis.semilogx(depths, [c[key_bem] for c in sweep], "o-", color="#1f77b4",
                      label="panel BEM (128)")
        axis.semilogx(depths, [c[key_mfs] for c in sweep], "s--", color="#d62728",
                      label="MFS reference (24 sources)")
        axis.axhline(key_u, color="k", ls=":", lw=1.4,
                     label="Ursell deep water (closed form)")
        axis.set_xlabel(r"depth $h$ [m]")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3, which="both")
        axis.legend(fontsize=8)
    axes[0].set_title(f"Finite-depth heave radiation, $ka={ka}$, $f/a=2$")
    fig.tight_layout()
    path = figdir / "depth_sweep.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(str(path))

    # 2. panel convergence ladder
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for h in sorted({c["depth_m"] for c in refinement}):
        subset = sorted(
            (c for c in refinement if c["depth_m"] == h), key=lambda c: c["panels"]
        )
        ns = [c["panels"] for c in subset]
        axes[0].loglog(ns, [c["bem_added_mass"] for c in subset], "o-",
                       label=f"h={h:g} m")
        axes[1].loglog(ns, [c["bem_damping"] for c in subset], "o-",
                       label=f"h={h:g} m")
    for axis, key_u, label in (
        (axes[0], ursell_a, r"added mass $A$ [kg/m]"),
        (axes[1], ursell_b, r"damping $B$ [kg/(m s)]"),
    ):
        axis.axhline(key_u, color="k", ls=":", lw=1.4, label="Ursell deep water")
        axis.set_xlabel("panel count N")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3, which="both")
        axis.legend(fontsize=8)
    axes[0].set_title("Panel convergence (heave)")
    fig.tight_layout()
    path = figdir / "convergence.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(str(path))

    # 3. radiated potential field map at the shallowest depth
    if field:
        path = _write_field_figure(out, radius, submergence, nu, ka,
                                   min(c["depth_m"] for c in sweep))
        if path is not None:
            written.append(path)
    return written


def _write_field_figure(
    out: Path,
    radius: float,
    submergence: float,
    nu: float,
    ka: float,
    depth: float,
) -> str | None:
    """Radiated-potential field map in the fluid strip (best effort)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from tensorbem.finite_depth import green_function as fd_green
        from tensorbem.finite_depth_solver import _solve_sources

        mesh = circle_mesh(128, radius, submergence)
        sources, _, _, _ = _solve_sources(mesh, nu, depth, "heave", 8, None)
        x = np.linspace(-3.5, 3.5, 160)
        z = np.linspace(-depth + 1e-3, -1e-3, 90)
        grid_x, grid_z = np.meshgrid(x, z)
        # kernel is (n_sources, n_targets): phi(target) = sources @ kernel
        kernel = fd_green(
            grid_x.ravel(), grid_z.ravel(),
            mesh.centers[:, 0][:, None], mesh.centers[:, 1][:, None],
            nu, depth, modes=256,
        )
        field = (sources @ kernel).reshape(grid_x.shape)
        fig, axis = plt.subplots(figsize=(7.2, 4.0))
        contour = axis.contourf(grid_x, grid_z, field.real, levels=40,
                                cmap="RdBu_r")
        axis.plot(mesh.centers[:, 0], mesh.centers[:, 1], "k-", lw=1.0)
        axis.set_xlabel(r"$x/a$")
        axis.set_ylabel(r"$z/a$")
        axis.set_title(
            rf"Radiated potential $\Re\phi$ (heave, $h={depth:g}$ m, $ka={ka}$)"
        )
        fig.colorbar(contour, ax=axis, label=r"$\Re\phi$ [m$^2$/s]")
        fig.tight_layout()
        figdir = out / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        path = figdir / "field_h4.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        return str(path)
    except Exception as error:  # pragma: no cover - figure is best effort
        print(f"field figure skipped: {error}")
        return None


if __name__ == "__main__":
    main()
