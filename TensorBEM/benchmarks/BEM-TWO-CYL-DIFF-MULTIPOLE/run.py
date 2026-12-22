#!/usr/bin/env python3
"""Run BEM-TWO-CYL-DIFF-MULTIPOLE benchmark case (one-click reproduce).

Two identical bottom-mounted vertical circular cylinders (radius ``a``, centre
spacing ``d``) in deep-water regular beam waves.  For a full-depth vertical
cylinder the 3-D diffraction problem separates into a 2-D exterior Helmholtz
problem, so the exact solution is obtained by the Fourier-Bessel multiple
scattering method with the Graf addition theorem (``reference.py``).  The
TensorBEM 3-D free-surface BEM (``solve_diffraction_3d`` on the union of two
``vertical_cylinder_hull_mesh`` hulls, deep draft 16a) is compared against it.

Metric (worst over the upstream and downstream cylinder):

    rel_error = |F_x^BEM - F_x^exact| / |F_x^exact|     (complex phasors)
    <= rel_tol = 0.08   on the finest mesh of the ladder

Usage:
    python TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/run.py \
        --ka 1.0 --d-over-a 3.0 --panels 24x4,40x6,48x7
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

from reference import multiple_scattering_solution  # noqa: E402
from tensorbem.diffraction_drift_maturity import vertical_cylinder_hull_mesh  # noqa: E402
from tensorbem.free_surface_solver3d import solve_diffraction_3d  # noqa: E402
from tensorbem.multibody3d import (  # noqa: E402
    combined_hull_mesh,
    mesh_displacement,
    multihull_chief_points,
    translated_hull,
    waterplane_area,
)

CASE_CODE = "BEM-TWO-CYL-DIFF-MULTIPOLE"
MISSION_ID = 33587


def parse_panels(text: str) -> list[tuple[int, int]]:
    panels: list[tuple[int, int]] = []
    for token in text.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if "x" not in token:
            raise ValueError(f"panel spec must look like 24x4, got {token!r}")
        n_theta, n_levels = token.split("x", 1)
        panels.append((int(n_theta), int(n_levels)))
    if not panels:
        raise ValueError("at least one n_theta x n_levels mesh is required")
    return panels


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # pragma: no cover - best effort provenance
        return "unknown"


def build_pair_mesh(
    radius: float,
    draft: float,
    spacing: float,
    n_theta: int,
    n_levels: int,
    grading: float,
):
    """Two translated cylinder hulls, their union mesh and per-hull CHIEF rows."""
    base = vertical_cylinder_hull_mesh(
        radius, draft, n_theta=n_theta, n_levels=n_levels, grading=grading
    )
    hull_up = translated_hull(base, dx=-0.5 * spacing)
    hull_down = translated_hull(base, dx=+0.5 * spacing)
    combined = combined_hull_mesh([hull_up, hull_down])
    chief = multihull_chief_points([hull_up, hull_down])
    return hull_up, hull_down, combined, chief


def mesh_validation(hull_up, hull_down, mesh, radius: float, draft: float, spacing: float) -> dict:
    """Geometry checks before trusting any hydrodynamic number."""
    wl_up = np.asarray(hull_up.vertices[np.unique(hull_up.waterline_edges.ravel())])
    wl_down = np.asarray(hull_down.vertices[np.unique(hull_down.waterline_edges.ravel())])
    centre_up = np.mean(wl_up[:, :2], axis=0)
    centre_down = np.mean(wl_down[:, :2], axis=0)
    measured_spacing = float(np.linalg.norm(centre_down - centre_up))
    wp_exact = math.pi * radius**2
    disp_exact = math.pi * radius**2 * draft
    area_exact = 2.0 * math.pi * radius * draft + math.pi * radius**2
    up_mask = mesh.centroids[:, 0] < 0.0
    wall = np.abs(mesh.normals[:, 2]) < 0.9
    r_wall = np.hypot(mesh.centroids[wall, 0] - np.where(up_mask[wall], centre_up[0], centre_down[0]),
                      mesh.centroids[wall, 1])
    return {
        "panels_total": int(mesh.panel_count),
        "panels_per_cylinder": int(up_mask.sum()),
        "centre_upstream_xy": [float(centre_up[0]), float(centre_up[1])],
        "centre_downstream_xy": [float(centre_down[0]), float(centre_down[1])],
        "centre_spacing_measured_m": measured_spacing,
        "centre_spacing_rel_error": abs(measured_spacing - spacing) / spacing,
        "waterplane_area_up_measured": float(waterplane_area(hull_up)),
        "waterplane_area_rel_error": abs(waterplane_area(hull_up) - wp_exact) / wp_exact,
        "displacement_up_measured": float(mesh_displacement(hull_up)),
        "displacement_rel_error": abs(mesh_displacement(hull_up) - disp_exact) / disp_exact,
        "wetted_area_measured": float(mesh.areas.sum()),
        "wetted_area_exact_two_bodies": 2.0 * area_exact,
        "wetted_area_rel_error": abs(float(mesh.areas.sum()) - 2.0 * area_exact) / (2.0 * area_exact),
        "wall_centroid_radius_mean_m": float(np.mean(r_wall)),
        "draft_m": float(-mesh.centroids[:, 2].min()),
    }


def bem_pair_forces(
    ka: float,
    d_over_a: float,
    *,
    radius: float,
    amplitude: float,
    density: float,
    gravity: float,
    draft_factor: float,
    grading: float,
    n_theta: int,
    n_levels: int,
) -> dict:
    """Solve the two-body diffraction BEM and return dimensionless surge phasors."""
    k = ka / radius
    spacing = d_over_a * radius
    draft = draft_factor * radius
    hull_up, hull_down, mesh, chief = build_pair_mesh(
        radius, draft, spacing, n_theta, n_levels, grading
    )
    geom = mesh_validation(hull_up, hull_down, mesh, radius, draft, spacing)
    t0 = time.time()
    result = solve_diffraction_3d(
        mesh,
        k,
        amplitude=amplitude,
        wave_angle=0.0,
        density=density,
        gravity=gravity,
        chief_points=chief,
    )
    elapsed = time.time() - t0
    omega = math.sqrt(gravity * k)
    scale = density * gravity * amplitude * radius
    up_mask = mesh.centroids[:, 0] < 0.0
    forces: dict[str, complex] = {}
    for name, mask in (("upstream", up_mask), ("downstream", ~up_mask)):
        fx = -1j * omega * density * complex(
            np.sum(mesh.areas[mask] * mesh.normals[mask, 0] * result.total_potential[mask])
        )
        forces[name] = complex(fx / scale)
    # total on both bodies must equal the 6-DOF surge excitation of the union mesh
    union_fx = complex(result.excitation_force[0] / scale)
    return {
        "n_theta": int(n_theta),
        "n_levels": int(n_levels),
        "grading": float(grading),
        "draft_factor": float(draft_factor),
        "panels_total": int(mesh.panel_count),
        "wall_time_s": float(elapsed),
        "solver_relative_residual": float(result.relative_residual),
        "solver_condition_number": float(result.condition_number),
        "solver_method": str(result.solve_method),
        "solver_least_squares_stationarity": float(result.least_squares_stationarity),
        "chief_points": int(np.asarray(result.chief_points_used).shape[0]),
        "geometry": geom,
        "forces": forces,
        "union_surge_fx": union_fx,
        "split_closure_rel_error": abs(forces["upstream"] + forces["downstream"] - union_fx)
        / max(abs(union_fx), 1e-30),
    }


def compare(got: dict, ref: dict) -> dict:
    """Complex / modulus / phase errors of both cylinders against the reference."""
    out: dict = {}
    for name in ("upstream", "downstream"):
        g = complex(got[name])
        r = complex(ref[name])
        out[name] = {
            "got": g,
            "ref": r,
            "complex_rel_error": abs(g - r) / abs(r),
            "modulus_rel_error": abs(abs(g) - abs(r)) / abs(r),
            "phase_error_deg": math.degrees(cmath.phase(g / r)),
        }
    out["worst_complex_rel_error"] = max(
        out["upstream"]["complex_rel_error"], out["downstream"]["complex_rel_error"]
    )
    return out


def _json_complex(value: complex) -> dict:
    return {
        "real": float(value.real),
        "imag": float(value.imag),
        "modulus": float(abs(value)),
        "phase_deg": float(math.degrees(cmath.phase(value))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ka", type=float, default=1.0, help="k*a")
    parser.add_argument("--d-over-a", type=float, default=3.0, help="centre spacing / radius")
    parser.add_argument("--radius", type=float, default=1.0, help="cylinder radius (m)")
    parser.add_argument("--amplitude", type=float, default=1.0, help="wave amplitude (m)")
    parser.add_argument("--density", type=float, default=1025.0, help="water density (kg/m3)")
    parser.add_argument("--gravity", type=float, default=9.80665, help="gravity (m/s2)")
    parser.add_argument("--draft-factor", type=float, default=16.0, help="draft / radius")
    parser.add_argument("--grading", type=float, default=2.5, help="vertical ring grading")
    parser.add_argument("--panels", type=str, default="24x4,40x6,48x7",
                        help="comma separated n_theta x n_levels ladder")
    parser.add_argument("--terms", type=int, default=36, help="reference harmonics M")
    parser.add_argument("--out", type=str, default=str(_HERE), help="output directory")
    parser.add_argument("--tag", type=str, default="", help="suffix for results/verdict files")
    parser.add_argument("--ref-only", action="store_true", help="only evaluate the exact reference")
    parser.add_argument("--rel-tol", type=float, default=0.08, help="acceptance tolerance")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    ref_sol = multiple_scattering_solution(
        args.ka, args.d_over_a, terms=args.terms, radius=args.radius,
        amplitude=args.amplitude, density=args.density, gravity=args.gravity,
    )
    ref_compact = {
        "upstream": ref_sol["upstream_complex"],
        "downstream": ref_sol["downstream_complex"],
    }
    ref_json = {
        "terms": ref_sol["terms"],
        "upstream": _json_complex(ref_sol["upstream_complex"]),
        "downstream": _json_complex(ref_sol["downstream_complex"]),
    }
    # reference truncation sensitivity (M-12 vs M) as a convergence statement
    ref_terms = {}
    for terms in sorted({args.terms, max(8, args.terms - 12), args.terms + 12}):
        alt = multiple_scattering_solution(
            args.ka, args.d_over_a, terms=terms, radius=args.radius,
            amplitude=args.amplitude, density=args.density, gravity=args.gravity,
        )
        ref_terms[str(terms)] = max(
            abs(alt["upstream_complex"] - ref_sol["upstream_complex"]),
            abs(alt["downstream_complex"] - ref_sol["downstream_complex"]),
        )
    print(f"reference (M={ref_sol['terms']}): upstream |F|={abs(ref_sol['upstream_complex']):.9f} "
          f"downstream |F|={abs(ref_sol['downstream_complex']):.9f}")

    results = {
        "case": CASE_CODE,
        "mission_id": MISSION_ID,
        "params": {
            "ka": args.ka,
            "d_over_a": args.d_over_a,
            "radius_m": args.radius,
            "amplitude_m": args.amplitude,
            "density_kg_m3": args.density,
            "gravity_m_s2": args.gravity,
            "draft_factor": args.draft_factor,
            "grading": args.grading,
            "reference_terms": args.terms,
            "rel_tol": args.rel_tol,
        },
        "reference": ref_json,
        "reference_truncation_abs_change": ref_terms,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": git_commit(),
        },
        "meshes": [],
    }

    if not args.ref_only:
        ladder = parse_panels(args.panels)
        results_path = out_dir / f"results{suffix}.json"
        for n_theta, n_levels in ladder:
            entry = bem_pair_forces(
                args.ka, args.d_over_a,
                radius=args.radius, amplitude=args.amplitude,
                density=args.density, gravity=args.gravity,
                draft_factor=args.draft_factor, grading=args.grading,
                n_theta=n_theta, n_levels=n_levels,
            )
            cmp = compare(entry["forces"], ref_compact)
            entry["comparison"] = {
                "upstream": {
                    "got": _json_complex(cmp["upstream"]["got"]),
                    "ref": _json_complex(cmp["upstream"]["ref"]),
                    "complex_rel_error": cmp["upstream"]["complex_rel_error"],
                    "modulus_rel_error": cmp["upstream"]["modulus_rel_error"],
                    "phase_error_deg": cmp["upstream"]["phase_error_deg"],
                },
                "downstream": {
                    "got": _json_complex(cmp["downstream"]["got"]),
                    "ref": _json_complex(cmp["downstream"]["ref"]),
                    "complex_rel_error": cmp["downstream"]["complex_rel_error"],
                    "modulus_rel_error": cmp["downstream"]["modulus_rel_error"],
                    "phase_error_deg": cmp["downstream"]["phase_error_deg"],
                },
                "worst_complex_rel_error": cmp["worst_complex_rel_error"],
            }
            entry["forces"] = {k: _json_complex(v) for k, v in entry["forces"].items()}
            entry["union_surge_fx"] = _json_complex(entry["union_surge_fx"])
            results["meshes"].append(entry)
            results_path.write_text(json.dumps(results, indent=2))
            print(f"n_theta={n_theta} n_levels={n_levels} panels={entry['panels_total']} "
                  f"time={entry['wall_time_s']:.1f}s residual={entry['solver_relative_residual']:.2e} "
                  f"| up err={cmp['upstream']['complex_rel_error']:.3%} "
                  f"down err={cmp['downstream']['complex_rel_error']:.3%} "
                  f"(modulus: {cmp['upstream']['modulus_rel_error']:.3%}, "
                  f"{cmp['downstream']['modulus_rel_error']:.3%})")
    else:
        results_path = out_dir / f"results_ref{suffix}.json"
        results_path.write_text(json.dumps(results, indent=2))

    if not results["meshes"]:
        print("reference-only run complete; no BEM mesh evaluated")
        return

    # Verdict is decided on the finest mesh in the ladder (max total panels).
    finest = max(results["meshes"], key=lambda item: item["panels_total"])
    worst = finest["comparison"]["worst_complex_rel_error"]
    verdict = "PASS" if worst <= args.rel_tol else "FAIL"
    notes = (
        f"Reference verified independently (TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/reference.py): "
        f"four machine-registered reference values reproduced to <1e-11 at M={args.terms}, "
        f"reference truncation change M->M±12 <= {max(ref_terms.values()):.2e}. "
        f"Verdict is evaluated on the finest mesh of the ladder "
        f"(n_theta={finest['n_theta']}, n_levels={finest['n_levels']}, "
        f"{finest['panels_total']} panels): worst complex F_x relative error {worst:.4f} "
        f"vs rel_tol {args.rel_tol}."
    )
    verdict_payload = {
        "mission_id": MISSION_ID,
        "round": 1,
        "case": CASE_CODE,
        "verdict": verdict,
        "headline": (
            f"{verdict} two-cylinder diffraction F_x complex relative error "
            f"{worst:.2%} (upstream {finest['comparison']['upstream']['complex_rel_error']:.2%}, "
            f"downstream {finest['comparison']['downstream']['complex_rel_error']:.2%}) "
            f"vs rel_tol {args.rel_tol:.0%} on {finest['panels_total']} panels"
        ),
        "ref": {
            "upstream_dimensionless_fx": results["reference"]["upstream"],
            "downstream_dimensionless_fx": results["reference"]["downstream"],
            "source": "Exact multiple-scattering Fourier-Bessel + Graf solution (MacCamy & Fuchs 1954; Spring & Monkmeyer 1974); verified independently to 1e-12",
            "terms": args.terms,
        },
        "got": {
            "mesh": {"n_theta": finest["n_theta"], "n_levels": finest["n_levels"],
                     "panels_total": finest["panels_total"]},
            "upstream_dimensionless_fx": finest["forces"]["upstream"],
            "downstream_dimensionless_fx": finest["forces"]["downstream"],
        },
        "rel_error": {
            "upstream_complex": finest["comparison"]["upstream"]["complex_rel_error"],
            "downstream_complex": finest["comparison"]["downstream"]["complex_rel_error"],
            "worst_complex": worst,
            "upstream_modulus": finest["comparison"]["upstream"]["modulus_rel_error"],
            "downstream_modulus": finest["comparison"]["downstream"]["modulus_rel_error"],
            "upstream_phase_deg": finest["comparison"]["upstream"]["phase_error_deg"],
            "downstream_phase_deg": finest["comparison"]["downstream"]["phase_error_deg"],
            "ladder": [
                {
                    "n_theta": item["n_theta"], "n_levels": item["n_levels"],
                    "panels_total": item["panels_total"],
                    "worst_complex": item["comparison"]["worst_complex_rel_error"],
                    "upstream_modulus": item["comparison"]["upstream"]["modulus_rel_error"],
                    "downstream_modulus": item["comparison"]["downstream"]["modulus_rel_error"],
                }
                for item in results["meshes"]
            ],
        },
        "tolerance": {"rel_tol": args.rel_tol,
                      "quantity": "worst relative error of complex horizontal wave force F_x on the upstream and downstream cylinders vs exact multiple scattering at ka=1.0"},
        "repro_cmd": f"python TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/run.py --ka {args.ka} "
                     f"--d-over-a {args.d_over_a} --panels {args.panels}",
        "artifacts": [
            "TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/case.json",
            "TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/reference.py",
            "TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/run.py",
            "TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/results.json",
            "TensorBEM/benchmarks/BEM-TWO-CYL-DIFF-MULTIPOLE/verdict.json",
        ],
        "notes": notes,
    }
    verdict_path = out_dir / f"verdict{suffix}.json"
    verdict_path.write_text(json.dumps(verdict_payload, indent=2))
    print(f"verdict: {verdict}  (worst complex rel error {worst:.4f} vs tol {args.rel_tol})")
    print(f"wrote {results_path} and {verdict_path}")


if __name__ == "__main__":
    main()
