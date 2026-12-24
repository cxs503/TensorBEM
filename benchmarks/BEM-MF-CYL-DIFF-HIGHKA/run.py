#!/usr/bin/env python3
"""Benchmark BEM-MF-CYL-DIFF-HIGHKA: MacCamy-Fuchs bottom-mounted cylinder
diffraction at high ka (ka = 3, 5; h/a = 3) -- horizontal force magnitude vs
the closed-form MacCamy-Fuchs series.

Physics
-------
A fixed, bottom-mounted, vertical circular cylinder of radius ``a = 1 m`` in
water of finite depth ``h = 3 m`` (so ``h/a = 3``) is hit by monochromatic
beam waves (``wave_angle = 0``) at high wavenumber ``ka in {3, 5}`` (short-wave
regime, ``k*h in {9, 15}``).  The horizontal (surge) diffraction force
magnitude ``|F_x|`` is computed by a 3-D free-surface BEM and graded against
the MacCamy & Fuchs (1955) closed form

    F_x = (4*rho*g*A/k**2) * tanh(k*h) / H_1^{(1)'}(k*a),

evaluated in-repo by ``tensorbem.analytic.maccamy_fuchs_diffraction``
(Bessel/Hankel, machine precision; computed at run time, zero hand-copy).

Solver and mesh
---------------
``tensorbem.free_surface_solver3d.solve_diffraction_3d`` -- the 3-D
free-surface (deep-water Kelvin) panel BEM with auto 3-D CHIEF irregular-
frequency suppression.  The mesh is a *closed* flat-panel cylinder: an
``n_theta x n_z`` quad grid on the side wall (each quad split into two
triangles) plus an ``n_theta``-triangle fan closing the bottom at ``z = -h``.
The bottom disk is required because ``WettedHullMesh`` admits only the
waterline ``z = 0`` as an open boundary; physically it mimics the seabed
(no-penetration).  The diffraction field decays as ``exp(k*z)`` below the
surface, so at the bottom (``z = -h``) it is ``~exp(-k*h) = exp(-9)`` (ka=3)
or ``exp(-15)`` (ka=5) of the surface value: the bottom disk feels negligible
pressure and the closed-body-in-infinite-depth model reproduces the
bottom-mounted finite-depth problem to ``O(exp(-2*k*h))``.  The deep-water
dispersion ``omega = sqrt(g*k)`` used by the solver differs from the finite-
depth ``omega = sqrt(g*k*tanh(k*h))`` by ``1 - tanh(9) ~ 2e-8``, negligible
against the 2 % tolerance.

Panel law
---------
``--panels`` is the *side-wall* triangle count ``2*n_theta*n_z`` with
``n_theta = 32`` fixed, so ``n_z = panels/64`` (panels must be a multiple of
64).  The total panel count is ``panels + n_theta`` (the bottom fan).  The
spec range 512-1024 wall panels maps to 544-1056 total panels.

Run (one-click reproduce):
    PYTHONPATH=src python3 benchmarks/BEM-MF-CYL-DIFF-HIGHKA/run.py \
        --ka 3.0 5.0 --panels 512 1024 --json results.json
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

import numpy as np  # noqa: E402

from tensorbem.analytic import maccamy_fuchs_diffraction  # noqa: E402
from tensorbem.free_surface_solver3d import (  # noqa: E402
    assemble_free_surface_operators_3d,
    solve_diffraction_3d,
)
from tensorbem.geometry3d import WettedHullMesh  # noqa: E402

# --- Case constants (see case.json) ---
RADIUS = 1.0
DEPTH = 3.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
WAVE_ANGLE = 0.0
N_THETA = 32
REL_TOL = 0.02          # spec tolerance: worst |F_x| rel error over ka in {3,5}
SPEC_PANELS = 1024      # graded run = finest wall-panel count in the spec range
MISSION_ID = 35021
ROUND = 1


def cylinder_mesh(a: float, h: float, n_theta: int, n_z: int) -> WettedHullMesh:
    """Closed flat-panel cylinder: side wall (n_theta x n_z) + bottom fan."""
    coords: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def vid(r: int, j: int) -> int:
        return r * n_theta + (j % n_theta)

    for r in range(n_z + 1):
        z = -h + r * h / n_z
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            coords.append((a * math.cos(th), a * math.sin(th), z))

    for r in range(n_z):
        for j in range(n_theta):
            j2 = (j + 1) % n_theta
            p00, p10 = vid(r, j), vid(r, j2)
            p01, p11 = vid(r + 1, j), vid(r + 1, j2)
            faces.append((p00, p10, p11))
            faces.append((p00, p11, p01))

    center = len(coords)
    coords.append((0.0, 0.0, -h))
    for j in range(n_theta):
        j2 = (j + 1) % n_theta
        faces.append((vid(0, j2), vid(0, j), center))

    return WettedHullMesh(np.asarray(coords, dtype=float),
                           np.asarray(faces, dtype=np.int64))


def run_one(ka: float, panels: int) -> dict:
    """Solve one (ka, panels) case and compare |F_x| to the closed form."""
    if panels % (2 * N_THETA) != 0:
        raise ValueError(f"panels must be a multiple of {2 * N_THETA}, got {panels}")
    n_z = panels // (2 * N_THETA)
    mesh = cylinder_mesh(RADIUS, DEPTH, N_THETA, n_z)
    n_panels = len(mesh.faces)
    nu = ka / RADIUS  # solver forms omega = sqrt(g*nu); deep water gives nu = k

    t0 = time.time()
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    t_asm = time.time() - t0
    t0 = time.time()
    res = solve_diffraction_3d(
        mesh=mesh, nu=nu, amplitude=WAVE_AMP, wave_angle=WAVE_ANGLE,
        density=DENSITY, gravity=GRAVITY, operators=ops,
    )
    t_solv = time.time() - t0

    Fx = complex(res.excitation_force[0])
    Fz = complex(res.excitation_force[2])
    ref = maccamy_fuchs_diffraction(
        ka, radius=RADIUS, depth=DEPTH, amplitude=WAVE_AMP,
        density=DENSITY, gravity=GRAVITY,
    )
    ref_Fx = complex(ref["force_x"])
    err = abs(abs(Fx) - abs(ref_Fx)) / abs(ref_Fx)

    print(f"ka={ka:.2f} panels={n_panels} (wall {panels}, n_z={n_z}): "
          f"asm {t_asm:.1f}s solve {t_solv:.1f}s")
    print(f"  Fx = {Fx:.6f}  |Fx| = {abs(Fx):.4f}")
    print(f"  ref Fx = {ref_Fx:.6f}  |ref| = {abs(ref_Fx):.4f}")
    print(f"  |Fx| rel err = {err:.4%}   Fz = {Fz:.4f}")
    print(f"  cond = {res.condition_number:.3f}  rel_res = {res.relative_residual:.3e} "
          f"method = {res.solve_method}")

    # Save the total potential + centroids for field figures (report).
    fields_dir = Path(__file__).resolve().parent / "fields"
    fields_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        fields_dir / f"ka{ka:g}_p{panels}.npz",
        centroids=mesh.centroids,
        total_potential=np.asarray(res.total_potential, dtype=np.complex128),
        scattered_potential=np.asarray(res.scattered_potential, dtype=np.complex128),
        ka=np.float64(ka), panels=np.int64(n_panels),
        n_theta=np.int64(N_THETA), n_z=np.int64(n_z),
        wavenumber=np.float64(nu), omega=np.float64(res.omega),
    )

    return {
        "ka": float(ka),
        "wall_panels": int(panels),
        "panels": int(n_panels),
        "n_theta": int(N_THETA),
        "n_z": int(n_z),
        "Fx_complex": f"{Fx:.10e}",
        "Fx_magnitude_N": float(abs(Fx)),
        "Fz_complex": f"{Fz:.10e}",
        "ref_Fx_complex": f"{ref_Fx:.10e}",
        "ref_Fx_magnitude_N": float(abs(ref_Fx)),
        "rel_error_Fx_magnitude": float(err),
        "pass_Fx": bool(err <= REL_TOL),
        "condition_number": float(res.condition_number),
        "relative_residual": float(res.relative_residual),
        "solve_method": str(res.solve_method),
        "wall_s": {"assemble": float(t_asm), "solve": float(t_solv)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", type=float, nargs="+", default=[3.0, 5.0])
    parser.add_argument("--panels", type=int, nargs="+", default=[SPEC_PANELS],
                        help="side-wall triangle count(s), multiple of "
                             f"{2 * N_THETA}")
    parser.add_argument("--json", dest="out_json",
                        default=str(Path(__file__).resolve().parent / "results.json"))
    args = parser.parse_args()

    runs = [run_one(ka, p) for ka in args.ka for p in args.panels]

    # Graded run = finest wall-panel count requested, per ka.
    graded = {}
    for ka in args.ka:
        cands = [r for r in runs if r["ka"] == ka]
        graded[ka] = max(cands, key=lambda r: r["panels"])

    worst = max(r["rel_error_Fx_magnitude"] for r in graded.values())
    verdict = "PASS" if worst <= REL_TOL else "FAIL"

    out_dir = Path(args.out_json).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(runs, f, indent=2)
    print(f"Results written to {args.out_json}")

    verdict_path = out_dir / "verdict.json"
    ref_block = {}
    got_block = {}
    err_block = {}
    for ka, r in graded.items():
        key = f"ka={ka:g}"
        ref_block[key] = {
            "force_magnitude_N": r["ref_Fx_magnitude_N"],
            "force_x_complex": r["ref_Fx_complex"],
        }
        got_block[key] = {
            "force_magnitude_N": r["Fx_magnitude_N"],
            "force_x_complex": r["Fx_complex"],
            "panels": r["panels"],
        }
        err_block[key] = r["rel_error_Fx_magnitude"]

    verdict_obj = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "case": "BEM-MF-CYL-DIFF-HIGHKA",
        "ref": {
            "source": "tensorbem.analytic.maccamy_fuchs_diffraction (closed-form "
                      "MacCamy-Fuchs series, depth=3.0 m, a=1.0 m), computed at "
                      "run time, zero hand-copy",
            **ref_block,
        },
        "got": {
            "solver": "tensorbem.free_surface_solver3d.solve_diffraction_3d "
                      "(3-D free-surface BEM, auto CHIEF), closed flat-panel "
                      "cylinder (side wall + bottom fan)",
            **got_block,
        },
        "rel_error": err_block,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "worst force_magnitude relative error over ka in {3.0,5.0}, "
                        "3-D free-surface BEM vs MacCamy-Fuchs closed form",
        },
        "repro_cmd": "PYTHONPATH=src python3 "
                     "benchmarks/BEM-MF-CYL-DIFF-HIGHKA/run.py "
                     f"--ka {' '.join(f'{k:g}' for k in args.ka)} "
                     f"--panels {' '.join(str(p) for p in args.panels)} "
                     f"--json {args.out_json}",
        "artifacts": [str(args.out_json)],
        "notes": f"Graded at wall panels {SPEC_PANELS} (finest in spec range "
                 f"512-1024). Deep-water free-surface BEM; finite-depth "
                 f"correction tanh(kh) with kh in {{9,15}} differs from 1 by "
                 f"<2.3e-8, negligible vs 2% tolerance.",
    }
    with open(verdict_path, "w") as f:
        json.dump(verdict_obj, f, indent=2)
    print(f"Verdict written to {verdict_path}: {verdict} (worst rel err "
          f"{worst:.4%} vs tol {REL_TOL:.0%})")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
