#!/usr/bin/env python3
"""Benchmark runner for BEM-SUBMERGED-SPHERE-DIFF.

Submerged sphere (a = 1 m, f/a = 2) deep-water wave diffraction: surge + heave
exciting forces vs the Thorne/Wang/Linton spherical-multipole reference.

Runs the 3-D deep-water Kelvin Green-function BEM solver
(:mod:`tensorbem.free_surface_solver3d`) on a closed geodesic sphere of radius
``a`` centred at ``(0, 0, -f)`` with ``f/a = 2``, for ``ka`` in {0.5, 1.0, 2.0},
and compares the complex diffraction exciting forces ``(F_x, F_z)`` against the
closed-form multipole solution
(:func:`tensorbem.analytic.submerged_sphere_wave_multipole`).

The surface measure follows the pre-declared production route of the
CASE-BEM-SUBMERGED-SPHERE-HAVELOCK case pool: the flat-triangle measure of an
inscribed icosphere underestimates ``4*pi*a**2`` by ~1.9 % at subdivision 2 and
the deficit maps one-to-one onto the coefficients, so the *spherical-patch*
measure (exact spherical triangle areas, ``sum(A) = 4*pi*a**2``) is used by
default.  ``--area-measure flat`` keeps the flat-panel control in the same
artifact, judged by the same 2 % band.

Run:
    python benchmarks/BEM-SUBMERGED-SPHERE-DIFF/run.py \
        --ka 0.5 1.0 2.0 --panels 320 --json results.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {SRC}")

from tensorbem.analytic import submerged_sphere_wave_multipole
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_diffraction_3d,
)
from tensorbem.geometry3d import spherical_patch_areas, submerged_sphere_mesh

# --- Case constants (from case.json) ---
RADIUS = 1.0
SUBMERGENCE = 2.0  # f/a = 2
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
REF_TERMS = 20
REL_TOL = 0.02

# icosphere subdivision -> panel count
_PANEL_TO_SUBDIV = {20: 0, 80: 1, 320: 2, 1280: 3}


def _resolve_subdivision(panels: int) -> int:
    if panels not in _PANEL_TO_SUBDIV:
        raise ValueError(
            f"panels must be one of {sorted(_PANEL_TO_SUBDIV)} "
            f"(icosphere subdivisions), got {panels}"
        )
    return _PANEL_TO_SUBDIV[panels]


def _panel_area_measure(mesh, area_measure: str) -> np.ndarray | None:
    """Return the surface-measure vector (None = flat panels)."""
    if area_measure == "flat":
        return None
    if area_measure == "spherical_patch":
        areas = spherical_patch_areas(
            mesh.vertices,
            mesh.faces,
            center=(0.0, 0.0, -float(SUBMERGENCE)),
            radius=float(RADIUS),
        )
        sphere_area = 4.0 * math.pi * float(RADIUS) ** 2
        deficit = abs(float(areas.sum()) - sphere_area) / sphere_area
        if deficit > 1.0e-9:
            raise ValueError(
                "spherical_patch measure violates sum(A) = 4*pi*a**2: "
                f"relative deficit {deficit:.3e}"
            )
        return areas
    raise ValueError(f"unknown area_measure {area_measure!r}")


def run_case(
    ka_values: list[float],
    panels: int,
    area_measure: str,
    out_dir: Path,
) -> dict:
    """Run the diffraction case and return the machine-readable report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subdivision = _resolve_subdivision(panels)
    mesh = submerged_sphere_mesh(
        subdivision, radius=RADIUS, submergence=SUBMERGENCE
    )
    areas = _panel_area_measure(mesh, area_measure)
    center = (0.0, 0.0, -float(SUBMERGENCE))
    n_panels = mesh.panel_count

    # Geometry precondition: displaced volume vs exact 4/3 pi a^3.
    exact_vol = (4.0 / 3.0) * math.pi * RADIUS**3
    vol_rel_err = abs(mesh.volume - exact_vol) / exact_vol

    rows = []
    worst_rel = 0.0
    worst_key = None
    for ka in ka_values:
        nu = float(ka) / RADIUS
        ref = submerged_sphere_wave_multipole(
            float(ka),
            radius=RADIUS,
            submergence=SUBMERGENCE,
            amplitude=WAVE_AMP,
            density=DENSITY,
            gravity=GRAVITY,
            n_terms=REF_TERMS,
        )
        t0 = time.time()
        ops = assemble_free_surface_operators_3d(
            mesh, nu, panel_areas=areas
        )
        diff = solve_diffraction_3d(
            mesh,
            nu,
            amplitude=WAVE_AMP,
            center=center,
            density=DENSITY,
            gravity=GRAVITY,
            operators=ops,
            panel_areas=areas,
        )
        elapsed = time.time() - t0

        fx_bem = complex(diff.excitation_force[0])
        fz_bem = complex(diff.excitation_force[2])
        fx_ref = complex(ref.excitation_force_x)
        fz_ref = complex(ref.excitation_force_z)

        e_fx = abs(fx_bem - fx_ref) / abs(fx_ref)
        e_fz = abs(fz_bem - fz_ref) / abs(fz_ref)
        if e_fx > worst_rel:
            worst_rel = float(e_fx)
            worst_key = f"ka={ka:.1f} |Fx|"
        if e_fz > worst_rel:
            worst_rel = float(e_fz)
            worst_key = f"ka={ka:.1f} |Fz|"

        rows.append(
            {
                "ka": float(ka),
                "n_panels": n_panels,
                "area_measure": area_measure,
                "subdivision": subdivision,
                "h_mean": mesh.h_mean,
                "elapsed_s": elapsed,
                "condition_number": float(ops.condition_number),
                "relative_residual": float(diff.relative_residual),
                "solve_method": diff.solve_method,
                "fx_bem": [float(fx_bem.real), float(fx_bem.imag)],
                "fx_ref": [float(fx_ref.real), float(fx_ref.imag)],
                "abs_fx_bem": float(abs(fx_bem)),
                "abs_fx_ref": float(abs(fx_ref)),
                "fx_rel_error": float(e_fx),
                "fz_bem": [float(fz_bem.real), float(fz_bem.imag)],
                "fz_ref": [float(fz_ref.real), float(fz_ref.imag)],
                "abs_fz_bem": float(abs(fz_bem)),
                "abs_fz_ref": float(abs(fz_ref)),
                "fz_rel_error": float(e_fz),
            }
        )

    verdict = "PASS" if worst_rel <= REL_TOL else "FAIL"
    return {
        "benchmark": "BEM-SUBMERGED-SPHERE-DIFF",
        "round": 1,
        "case": {
            "code": "BEM-SUBMERGED-SPHERE-DIFF",
            "radius_m": RADIUS,
            "submergence_m": SUBMERGENCE,
            "submergence_ratio": SUBMERGENCE / RADIUS,
            "density_kg_m3": DENSITY,
            "gravity_m_s2": GRAVITY,
            "wave_amplitude_m": WAVE_AMP,
            "n_terms_ref": REF_TERMS,
            "rel_tol": REL_TOL,
        },
        "geometry": {
            "n_panels": n_panels,
            "subdivision": subdivision,
            "area_measure": area_measure,
            "h_mean": mesh.h_mean,
            "displaced_volume_m3": mesh.volume,
            "exact_volume_m3": exact_vol,
            "volume_rel_error": vol_rel_err,
            "surface_area_m2": mesh.surface_area,
            "exact_surface_area_m2": 4.0 * math.pi * RADIUS**2,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "results": rows,
        "worst_rel_error": worst_rel,
        "worst_key": worst_key,
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--panels", type=int, default=320)
    parser.add_argument(
        "--area-measure",
        choices=["flat", "spherical_patch"],
        default="spherical_patch",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    out_dir = Path(__file__).parent
    report = run_case(args.ka, args.panels, args.area_measure, out_dir)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
        print(f"\n[written] {args.json}")


if __name__ == "__main__":
    main()
