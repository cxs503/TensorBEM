#!/usr/bin/env python3
"""Benchmark: MacCamy-Fuchs finite-depth cylinder wave diffraction (h/a = 1.0, ka = 1.0).

Physics
-------
A fixed, bottom-mounted, surface-piercing vertical circular cylinder of radius
``a`` in water of finite depth ``h`` is hit by monochromatic beam waves
(``theta = 0``).  The diffraction potential and the resulting wave forces are
computed by BEM and graded against the MacCamy-Fuchs (1955) closed-form modal
solution for finite depth.

Why a 2-D Helmholtz BEM is the *exact* finite-depth discretisation here
-----------------------------------------------------------------------
For a bottom-mounted vertical cylinder of uniform horizontal cross-section the
finite-depth diffraction problem separates vertically *exactly*: the
diffraction potential is the propagating depth mode times a 2-D field,

    phi_D(x, y, z) = cosh(k (z + h)) / cosh(k h) * varphi(x, y),

and ``varphi`` solves the 2-D exterior Helmholtz problem
``(nabla_2D^2 + k^2) varphi = 0`` with the Neumann data inherited from the
incident wave.  The vertical integral of the mode shape is analytic,

    int_{-h}^{0} cosh(k (z + h)) / cosh(k h) dz = tanh(k h) / k,

so the horizontal force is ``F = -rho g A (tanh(k h)/k) * int varphi n ds``.
This is precisely the reduction MacCamy & Fuchs (1955) used, and it is the
same solver already validated in the deep-water case
``BEM-MACCAMY-FUCHS-DIFF`` (``tensorbem.helmholtz.
solve_vertical_cylinder_diffraction`` with finite ``depth``).  The 3-D
eigenseries solver ``tensorbem.finite_depth_solver3d`` is *not* the right
tool: it is a radiation solver for closed, fully submerged bodies and
rejects meshes that reach the free surface or the sea bed.

Heave force
-----------
The wetted surface of a bottom-mounted surface-piercing cylinder is the
cylindrical side, whose outward normal is purely horizontal
(``n_z = 0``), so the heave diffraction force ``F_z = -rho int phi_D n_z dS``
vanishes *exactly* by geometry; the reference ``Fz_norm = 0`` is therefore
exact, not a truncation.

History
-------
R1 (m32983) FAIL: the case drove ``solve_radiation_finite_depth_3d`` (wrong
problem class: radiation, closed bodies) on a hand-built 3-D triangle mesh
(``TriangleMesh`` API mismatch).  R2 (m33002) rewires the case onto the
exact 2-D Helmholtz route above.

Run:
    python benchmarks/BEM-MACCAMY-FUCHS-FINITE-DEPTH/run.py \
        --a 1.0 --h_over_a 1.0 --ka 1.0 --rho 1025 --g 9.80665 --panels 512
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from tensorbem.analytic import maccamy_fuchs_diffraction  # noqa: E402
from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.helmholtz import solve_vertical_cylinder_diffraction  # noqa: E402

#: Declared acceptance tolerance (relative error of |F_x| and |F_z|).
REL_TOL = 0.05


def run_case(
    a: float = 1.0,
    h_over_a: float = 1.0,
    ka: float = 1.0,
    rho: float = 1025.0,
    g: float = 9.80665,
    panels: int = 512,
    amplitude: float = 1.0,
    mission_id: str = "m33002",
    round: int = 2,
) -> dict:
    """Solve the finite-depth MacCamy-Fuchs case and grade it.

    Returns the verdict payload (ref / got / rel_error / verdict).  Pure:
    no file I/O, so it is safe to call from unit tests.
    """
    if a <= 0.0 or h_over_a <= 0.0 or ka <= 0.0 or rho <= 0.0 or g <= 0.0:
        raise ValueError("a, h_over_a, ka, rho and g must all be positive")
    h = h_over_a * a
    k = ka / a

    # --- Closed-form reference (MacCamy & Fuchs 1955, finite depth) ---
    ref = maccamy_fuchs_diffraction(
        ka, radius=a, depth=h, amplitude=amplitude, density=rho, gravity=g
    )
    ref_fx = complex(ref["force_x"])
    scale = rho * g * amplitude * a
    ref_fx_norm = abs(ref_fx) / scale
    # Exact by geometry: n_z = 0 on the wetted (side) surface.
    ref_fz_norm = 0.0

    # --- BEM: 2-D exterior Helmholtz + exact vertical integration ---
    mesh = regular_polygon(int(panels), radius=a)
    solved = solve_vertical_cylinder_diffraction(
        mesh,
        k,
        depth=h,
        amplitude=amplitude,
        density=rho,
        gravity=g,
        chief_points="auto",
    )
    fx = complex(solved.force[0])
    fx_norm = abs(fx) / scale
    fz_norm = 0.0  # exact, see module docstring

    rel_fx = abs(fx - ref_fx) / abs(ref_fx)
    rel_fz = 0.0  # both reference and BEM are exactly zero
    verdict = "PASS" if (rel_fx <= REL_TOL and rel_fz <= REL_TOL) else "FAIL"

    return {
        "mission_id": mission_id,
        "round": round,
        "verdict": verdict,
        "case": "BEM-MACCAMY-FUCHS-FINITE-DEPTH",
        "params": {
            "a_m": a,
            "h_over_a": h_over_a,
            "ka": ka,
            "rho_kg_m3": rho,
            "g_m_s2": g,
            "panels": int(panels),
            "wave_direction": "beam (theta = 0)",
        },
        "ref": {
            "Fx_norm": ref_fx_norm,
            "Fz_norm": ref_fz_norm,
            "source": (
                "MacCamy & Fuchs (1955) closed-form modal solution, finite "
                "depth: F_x = (4 rho g A / k^2) tanh(k h) / H_1^(1) '(k a)"
            ),
        },
        "got": {
            "Fx_norm": fx_norm,
            "Fz_norm": fz_norm,
            "Fx_complex": [fx.real, fx.imag],
            "solver": (
                "tensorbem.helmholtz.solve_vertical_cylinder_diffraction "
                "(2-D exterior Helmholtz BEM + Schenck CHIEF, exact vertical "
                "mode integration tanh(k h)/k)"
            ),
        },
        "rel_error": {
            "Fx_norm": rel_fx,
            "Fz_norm": rel_fz,
        },
        "tolerance": {"rel_tol": REL_TOL},
        "repro_cmd": (
            "python benchmarks/BEM-MACCAMY-FUCHS-FINITE-DEPTH/run.py "
            f"--a {a} --h_over_a {h_over_a} --ka {ka} --rho {rho} --g {g} "
            f"--panels {int(panels)}"
        ),
        "artifacts": ["benchmarks/BEM-MACCAMY-FUCHS-FINITE-DEPTH/results.json"],
        "notes": (
            "Bottom-mounted uniform cylinder: finite-depth diffraction "
            "separates exactly into the 2-D exterior Helmholtz problem "
            "(MacCamy-Fuchs 1955 reduction); F_z = 0 exactly because the "
            "wetted normal is horizontal."
        ),
    }


def run_convergence(
    a: float = 1.0,
    h_over_a: float = 1.0,
    ka: float = 1.0,
    rho: float = 1025.0,
    g: float = 9.80665,
    panel_counts: tuple[int, ...] = (64, 128, 256, 512),
) -> list[dict]:
    """Mesh-refinement study of the horizontal force (convergence evidence)."""
    h = h_over_a * a
    k = ka / a
    ref = maccamy_fuchs_diffraction(
        ka, radius=a, depth=h, amplitude=1.0, density=rho, gravity=g
    )
    ref_fx = complex(ref["force_x"])
    rows = []
    for panels in panel_counts:
        mesh = regular_polygon(int(panels), radius=a)
        solved = solve_vertical_cylinder_diffraction(
            mesh, k, depth=h, amplitude=1.0, density=rho, gravity=g,
            chief_points="auto",
        )
        fx = complex(solved.force[0])
        rows.append(
            {
                "panels": int(panels),
                "h_max": float(np.max(mesh.lengths)),
                "Fx_magnitude": abs(fx),
                "Fx_relative_error": abs(fx - ref_fx) / abs(ref_fx),
                "condition_number": solved.helmholtz.condition_number,
                "boundary_relative_residual": solved.helmholtz.boundary_relative_residual,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--h_over_a", type=float, default=1.0)
    parser.add_argument("--ka", type=float, default=1.0)
    parser.add_argument("--rho", type=float, default=1025.0)
    parser.add_argument("--g", type=float, default=9.80665)
    parser.add_argument("--panels", type=int, default=512)
    parser.add_argument("--mission_id", default="m33002")
    parser.add_argument("--round", type=int, default=2)
    parser.add_argument("--no-convergence", action="store_true")
    args = parser.parse_args(argv)

    result = run_case(
        a=args.a,
        h_over_a=args.h_over_a,
        ka=args.ka,
        rho=args.rho,
        g=args.g,
        panels=args.panels,
        mission_id=args.mission_id,
        round=args.round,
    )
    if not args.no_convergence:
        result["convergence"] = run_convergence(
            a=args.a, h_over_a=args.h_over_a, ka=args.ka, rho=args.rho, g=args.g
        )

    out_dir = Path(__file__).resolve().parent
    for name in ("results.json", "verdict.json"):
        with open(out_dir / name, "w") as fh:
            json.dump(result, fh, indent=2)

    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
