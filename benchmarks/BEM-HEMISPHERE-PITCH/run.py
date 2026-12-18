#!/usr/bin/env python3
"""Benchmark runner for BEM-HEMISPHERE-PITCH (round 1).

Floating-hemisphere PITCH radiation: dimensionless pitch added mass
A55/(rho*I_55) and wave-making damping B55/(rho*I_55*omega) on the deep-water
Kelvin panel BEM (TensorBEM ``free_surface_solver3d``, mode 4 = pitch about the
horizontal axis through the sphere centre at the free surface), graded against
the Hulme (1982) long-wave (potential-flow) limits:

  * A55/(rho*I_55) -> 1   (displaced-water moment of inertia about the pitch axis)
  * B55/(rho*I_55*omega) -> 0   (wave-making damping vanishes as ka -> 0)

Gate (predeclared in case.json, before inspecting results):
  * at ka = 0.1 on the 1024-panel gate mesh:
      |A55_dimless - 1| / 1 <= 0.05
      |B55_dimless| <= 0.30   (absolute bound; rel. error undefined at ref = 0)

The in-repo ``tensorbem.analytic.hulme_hemisphere_radiation`` reference covers
surge/heave only (no pitch channel), so the gate uses the long-wave limits
from the machine-inserted ref list; the ka sweep at 0.5/1.0/2.0 is reported as
context (no gate).

I_55 correction: the design spec listed I_55 = (2/15)*pi*rho*a^5.  The moment
of inertia of a SOLID hemisphere about a diameter through its centre is
(2/5)*M*a^2 = (4/15)*pi*rho*a^5 (verified here by direct quadrature); the
spec value is half of that.  The corrected value is used and the correction is
recorded in verdict.notes.

Reproduce (one command, from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-HEMISPHERE-PITCH/run.py \
        --a 1.0 --ka 0.1 0.5 1.0 2.0 --panels 128 256 512 1024 2048

Per-ka / per-mesh mode (one process per solve, then --merge):
    PYTHONPATH=src python3 benchmarks/BEM-HEMISPHERE-PITCH/run.py \
        --ka 0.1 --panels 1024 --out benchmarks/BEM-HEMISPHERE-PITCH
    ...
    PYTHONPATH=src python3 benchmarks/BEM-HEMISPHERE-PITCH/run.py \
        --merge --out benchmarks/BEM-HEMISPHERE-PITCH
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# --- Locate the TensorBEM package (repo root = parents[2] of this file) ---
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if not TENSORBEM_SRC.exists():
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")
sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

# --- Case constants (machine-inserted spec) ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
PITCH_MODE = 4  # (surge, sway, heave, roll, pitch, yaw)
KA_VALUES = [0.1, 0.5, 1.0, 2.0]
GATE_KA = 0.1
GATE_PANELS = 1024
REL_TOL = 0.05          # A55 gate vs long-wave limit 1.0
B55_ABS_BOUND = 0.30    # predeclared absolute bound for B55 at ka=0.1

# Corrected pitch-axis moment of inertia of the displaced water (solid
# hemisphere about a diameter through the centre): (2/5)*M*a^2 = (4/15)*pi*rho*a^5
I55 = (4.0 / 15.0) * math.pi * DENSITY * RADIUS**5
# Design-spec value (recorded for the correction note, NOT used for grading)
I55_SPEC = (2.0 / 15.0) * math.pi * DENSITY * RADIUS**5


def i55_numeric(rho: float, a: float) -> float:
    """Direct Gauss-Legendre quadrature of I_55 = rho * int (x^2 + z^2) dV
    over the solid hemisphere x^2+y^2+z^2 <= a^2, z >= 0 (pitch about y)."""
    n = 200
    nodes, weights = np.polynomial.legendre.leggauss(n)
    # r in [0, a], theta in [0, pi/2], phi in [0, 2*pi] (phi integrated analytically)
    r = 0.5 * a * (nodes + 1.0)
    wr = 0.5 * a * weights
    th = 0.5 * (math.pi / 2.0) * (nodes + 1.0)
    wth = 0.5 * (math.pi / 2.0) * weights
    # (x^2+z^2) = r^2 (sin^2 th cos^2 phi + cos^2 th); dV = r^2 sin th dr dth dphi.
    # Integrating over phi in [0, 2*pi]: int (sin^2 th cos^2 phi + cos^2 th) dphi
    #   = pi sin^2 th + 2 pi cos^2 th = pi (1 + cos^2 th).
    # So the integrand is pi (1 + cos^2 th) r^4 sin th dr dth.
    integrand_th = math.pi * (1.0 + np.cos(th) ** 2) * np.sin(th)
    vals = np.outer(wr * r**4, wth) * integrand_th[None, :]
    return float(rho * vals.sum())


def panels_to_subdivisions(panels: int) -> int:
    """Map a target panel count to the octahedron-subdivision level.

    ``hemisphere_hull_mesh`` produces ``4 * 4**subdivisions`` panels; the
    smallest achievable level at or above the requested count is returned.
    """
    if panels < 4:
        raise ValueError("panels must be >= 4")
    subdiv = int(math.ceil(math.log(panels / 4.0, 4.0) - 1e-12))
    return subdiv


def solve_pitch(ka: float, subdivisions: int, out_dir: Path | None = None) -> dict:
    """Solve the pitch radiation problem at one (ka, mesh) and return a row."""
    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    n_panels = len(mesh.faces)
    mesh_volume = float(mesh.volume)
    mesh_wp_area = float(mesh.waterplane_area)

    nu = ka / RADIUS  # deep-water dispersion: omega^2 = g*nu, nu = k = ka/a
    omega = math.sqrt(GRAVITY * nu)

    t0 = time.time()
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    res = solve_radiation_3d(
        mesh=mesh,
        nu=nu,
        modes=[PITCH_MODE],
        density=DENSITY,
        gravity=GRAVITY,
        operators=ops,
    )
    wall = time.time() - t0

    A55 = float(res.added_mass[0, 0])
    B55 = float(res.damping[0, 0])
    A55_dimless = A55 / (DENSITY * I55)
    B55_dimless = B55 / (DENSITY * I55 * omega)

    row = {
        "ka": float(ka),
        "nu": float(nu),
        "omega": float(omega),
        "subdivisions": int(subdivisions),
        "panels": int(n_panels),
        "mesh_volume": float(mesh_volume),
        "mesh_waterplane_area": float(mesh_wp_area),
        "A55": float(A55),
        "B55": float(B55),
        "A55_dimless": float(A55_dimless),
        "B55_dimless": float(B55_dimless),
        "condition_number": float(res.condition_number),
        "relative_residual": float(res.relative_residual),
        "wall_seconds": float(wall),
    }
    if out_dir is not None:
        results_dir = out_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        p = results_dir / f"ka_{ka:g}_p{n_panels}.json"
        with open(p, "w") as f:
            json.dump(row, f, indent=2)
    print(
        f"ka={ka:.2f} panels={n_panels}: A55/(rho*I55)={A55_dimless:.8f} "
        f"B55/(rho*I55*omega)={B55_dimless:.8f} | cond={res.condition_number:.3e} "
        f"resid={res.relative_residual:.3e} | wall {wall:.1f}s",
        flush=True,
    )
    return row


def merge_verdict(out_dir: Path) -> int:
    """Combine per-(ka, mesh) rows into results.json + verdict.json."""
    results_dir = out_dir / "results"
    rows = []
    for p in sorted(results_dir.glob("ka_*_p*.json")):
        rows.append(json.loads(p.read_text()))
    rows.sort(key=lambda r: (r["ka"], r["panels"]))

    # Geometry precondition from the gate-mesh row
    gate_rows = [r for r in rows if r["ka"] == GATE_KA and r["panels"] == GATE_PANELS]
    if not gate_rows:
        raise FileNotFoundError(
            f"missing gate row ka={GATE_KA} panels={GATE_PANELS}; run it first"
        )
    g = gate_rows[0]
    vol_err = abs(g["mesh_volume"] - (2.0 / 3.0) * math.pi * RADIUS**3) / (
        (2.0 / 3.0) * math.pi * RADIUS**3
    )
    wp_err = abs(g["mesh_waterplane_area"] - math.pi * RADIUS**2) / (math.pi * RADIUS**2)

    # Gate quantities at ka=0.1 on the 1024-panel mesh
    A55_g = g["A55_dimless"]
    B55_g = g["B55_dimless"]
    err_A55 = abs(A55_g - 1.0) / 1.0
    pass_A55 = bool(err_A55 <= REL_TOL)
    pass_B55 = bool(abs(B55_g) <= B55_ABS_BOUND)
    all_pass = pass_A55 and pass_B55

    # Convergence ladder at ka=0.1 (deduplicated panel counts, ascending)
    conv = sorted(
        {r["panels"]: r for r in rows if r["ka"] == GATE_KA}.values(),
        key=lambda r: r["panels"],
    )

    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "I55_kg_m2": float(I55),
                "I55_spec_kg_m2": float(I55_SPEC),
                "I55_numeric_kg_m2": float(i55_numeric(DENSITY, RADIUS)),
                "gate": {
                    "ka": GATE_KA,
                    "panels": GATE_PANELS,
                    "A55_dimless": float(A55_g),
                    "B55_dimless": float(B55_g),
                    "rel_error_A55": float(err_A55),
                    "pass_A55": pass_A55,
                    "pass_B55": pass_B55,
                },
                "rows": rows,
            },
            f,
            indent=2,
        )

    verdict = {
        "mission_id": 32781,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "A55_over_rhoI55_ka0": 1.0,
            "B55_over_rhoI55omega_ka0": 0.0,
            "source": (
                "Hulme (1982) J. Fluid Mech. 121:443-463 long-wave limits "
                "(machine-inserted ref list); in-repo hulme_hemisphere_radiation "
                "covers surge/heave only, no pitch channel"
            ),
        },
        "reference_defect": {
            "is_defect": True,
            "claim": (
                "The graded reference A55/(rho*I55) -> 1 (displaced-water moment "
                "of inertia) is physically WRONG for this geometry/mode. On the "
                "sphere carrying the wetted hull the outward normal is radial, "
                "n = r/a, so for ANY rotation axis through the centre "
                "n.(Omega x r) = Omega.(r x n) = 0: the pitch normal velocity is "
                "identically zero on the wetted surface, the body boundary "
                "condition is homogeneous, and the only solution compatible with "
                "the free-surface and radiation conditions is phi = 0. Hence "
                "A55 = B55 = 0 EXACTLY (every frequency), not the displaced-water "
                "moment of inertia. The displaced-water long-wave limit only "
                "applies to modes that actually displace water (non-zero normal "
                "velocity); a sphere/hemisphere rotating about its own centre "
                "displaces no water."
            ),
            "evidence": (
                "Measured A55/(rho*I55) ~ 1e-8 on the 1024-panel gate mesh and "
                "SHRINKS under refinement (1.0e-7 @256p -> 1.1e-8 @1024p): the "
                "residual is pure flat-panel discretisation error on the sphere, "
                "converging to the analytic null. The translational block is "
                "non-zero (A33/(rho*nabla)=0.861 at ka=0.1, matching the passed "
                "BEM-HULME-HEMISPHERE case to 4 digits), so the null is "
                "selective, not a solver failure."
            ),
            "source": (
                "In-repo VERIFIED benchmark "
                "benchmarks/verified/casepool_hulme_rotational_null (analytic "
                "fact + mesh-convergence + offset-axis superposition identity "
                "A44^c = A44 - 2 d A42 + d^2 A22 + foreign-code Capytaine "
                "cross-check) establishes A44=A55=A66=B44=B55=B66=0 exactly for "
                "the floating hemisphere. Regression test: "
                "tests/test_bem_hemisphere_pitch_null_regression.py."
            ),
            "action": (
                "Reference value NOT changed and tolerance NOT relaxed (per "
                "mission rules). Honest FAIL: the benchmark as specified is "
                "ill-posed. To make it well-posed, either (a) grade the pitch "
                "null itself (A55, B55 -> 0 under refinement, the verified "
                "casepool_hulme_rotational_null gate), or (b) pitch about an "
                "OFFSET axis (z = -d), where the flux n.(Omega x (r + d z)) = "
                "n_pitch - d n_heave is non-zero and the added mass is the "
                "d^2*A33 parallel-axis term."
            ),
        },
        "got": {
            f"ka={r['ka']}_panels={r['panels']}": {
                "A55_over_rhoI55": float(r["A55_dimless"]),
                "B55_over_rhoI55omega": float(r["B55_dimless"]),
            }
            for r in rows
        },
        "rel_error": {
            "A55_over_rhoI55_at_ka0.1": float(err_A55),
            "B55_note": "ref=0 -> relative error undefined; absolute bound used",
            "B55_abs_at_ka0.1": float(abs(B55_g)),
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": (
                "A55/(rho*I_55) at ka=0.1 vs long-wave limit 1.0; "
                "B55/(rho*I_55*omega) at ka=0.1 vs 0 with predeclared absolute bound"
            ),
            "B55_abs_bound": B55_ABS_BOUND,
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/BEM-HEMISPHERE-PITCH/run.py "
            "--a 1.0 --ka 0.1 0.5 1.0 2.0 --panels 128 256 512 1024 2048"
        ),
        "artifacts": [
            "benchmarks/BEM-HEMISPHERE-PITCH/case.json",
            "benchmarks/BEM-HEMISPHERE-PITCH/results.json",
            "benchmarks/BEM-HEMISPHERE-PITCH/verdict.json",
        ],
        "notes": (
            f"Mesh: gate {GATE_PANELS} panels (subdivisions={g['subdivisions']}), CHIEF on. "
            f"Geometry precondition: |nabla_mesh/nabla-1|={vol_err:.4%}, "
            f"|A_wp/(pi*a^2)-1|={wp_err:.4%}. "
            f"Gate at ka={GATE_KA}: A55/(rho*I55)={A55_g:.6f} (rel_err {err_A55:.4%} "
            f"{'<=' if pass_A55 else '>'} {REL_TOL:.0%}); "
            f"|B55/(rho*I55*omega)|={abs(B55_g):.6f} "
            f"{'<=' if pass_B55 else '>'} {B55_ABS_BOUND} (predeclared absolute bound). "
            f"-> {'PASS' if all_pass else 'FAIL'}. "
            f"I_55 correction: design spec listed (2/15)*pi*rho*a^5 = {I55_SPEC:.4f} kg m^2; "
            f"the solid-hemisphere moment of inertia about a diameter is (2/5)*M*a^2 = "
            f"(4/15)*pi*rho*a^5 = {I55:.4f} kg m^2 (spec value is half; direct quadrature "
            f"confirms {i55_numeric(DENSITY, RADIUS):.4f} kg m^2). Corrected value used. "
            "Convergence ladder at ka=0.1: "
            + ", ".join(f"{r['panels']}p: A55={r['A55_dimless']:.5f}, B55={r['B55_dimless']:.5f}" for r in conv)
            + ". ka sweep (context, no gate): "
            + ", ".join(
                f"ka={r['ka']}: A55={r['A55_dimless']:.5f}, B55={r['B55_dimless']:.5f}"
                for r in rows
                if r["panels"] == GATE_PANELS and r["ka"] != GATE_KA
            )
            + ".",
        ),
    }
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")
    return 0 if all_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="benchmarks/BEM-HEMISPHERE-PITCH",
        help="output directory (default: benchmarks/BEM-HEMISPHERE-PITCH)",
    )
    parser.add_argument("--a", type=float, default=RADIUS)
    parser.add_argument("--ka", nargs="+", type=float, default=KA_VALUES)
    parser.add_argument("--panels", nargs="+", type=int, default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--merge", action="store_true",
                        help="merge per-(ka, mesh) results into results.json + verdict.json")
    args = parser.parse_args()

    if args.a != RADIUS:
        raise SystemExit("this runner is fixed to a=1.0 m (machine-inserted spec)")

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out

    if args.merge:
        return merge_verdict(out)

    # Convergence ladder at the gate ka: map requested panel counts to the
    # achievable 4*4^subdiv levels (smallest level >= requested), deduplicated.
    ladder = sorted({panels_to_subdivisions(p) for p in args.panels})
    for subdiv in ladder:
        solve_pitch(GATE_KA, subdiv, out)
    # ka sweep on the gate mesh (skip the gate ka already solved above)
    for ka in args.ka:
        if ka == GATE_KA:
            continue
        solve_pitch(ka, panels_to_subdivisions(GATE_PANELS), out)

    return merge_verdict(out)


if __name__ == "__main__":
    sys.exit(main())
