#!/usr/bin/env python3
"""T1 full-band validation driver: floating-hemisphere radiation A11/A33 vs
Hulme (1982) over ka in [0.05, 2.0].

Predeclared experiment (fixed before any band number was produced)
-------------------------------------------------------------------
Decision
    Does the 3-D deep-water Kelvin Green-function BEM in TensorBEM reproduce
    the Hulme (1982) floating-hemisphere radiation added mass A11 (surge) and
    A33 (heave) to better than 3 % relative error across the *full* band
    ka in [0.05, 2.0], on the verified 1024-panel case mesh?

Alternatives considered
    (a) 1024-panel case mesh across the whole band (what is tested);
    (b) push the panel count at high ka (out of scope for T1; the case-pool
        evidence already shows A11/A33 < 0.6 % error at ka = 2.0 on this mesh);
    (c) honest-FAIL branch (report the full table, no threshold relaxation).

Primary metrics (unit-velocity amplitude, exp(-i*omega*t), a = 1)
    A11_dimless = A11/(rho*nabla), A33_dimless = A33/(rho*nabla),
    nabla = 2*pi/3 (exact displaced volume).  B11/B33 are also reported for
    completeness but the T1 gate is on A11/A33.

Reference (the quantity being trusted)
    Hulme (1982) J. Fluid Mech. 121:443-463 wave-free multipole expansion,
    recomputed by four independent routes (see reference_routes.py):
    R1 in-repo 144 terms, R2 in-repo 288 terms, R3 independent scipy
    implementation, R4 independent surface-integral evaluation.  The primary
    reference for grading is R1; the four-route spread is a precondition.

Thresholds (predeclared)
    G1  worst |rel err| of A11 and A33 (BEM vs R1) over all ka in the band
        < 3 %.  Every ka is reported, passing or not.
    G2  geometry precondition on the case mesh: |nabla_mesh/nabla - 1| < 2 %
        and |A_wp,mesh/(pi*a^2) - 1| < 2 %.
    G3  reference self-consistency: the max pairwise relative spread among
        R1..R4 for A11 and for A33 is < 0.5 % at every ka (the reference must
        be trustworthy before the solver is graded).
    Stopping rule: if G1 fails at any ka the run is reported as FAIL with the
        full table; no threshold is relaxed after inspecting results.

Controls / confounders
    * constant-panel resolution (subdivisions = 4 -> 1024 panels);
    * interior CHIEF null-field equations on (chief_points = "auto");
    * reference truncation (144 vs 288 terms) shown negligible by G3;
    * the band stays at or below ka = 2.0, away from the first irregular
      frequency (ka ~ 2.58 for this waterplane).

Reproduce (one shard per ka; the full run is the union over shards)
    PYTHONPATH=src python3 benchmarks/bem-hulme-hemisphere-rad/run_ka_range.py \
        --ka 0.05 --out benchmarks/bem-hulme-hemisphere-rad/results
    ... (one process per ka) ...
    PYTHONPATH=src python3 benchmarks/bem-hulme-hemisphere-rad/run_ka_range.py \
        --merge --out benchmarks/bem-hulme-hemisphere-rad/results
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

from tensorbem.free_surface_solver3d import (  # noqa: E402
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh  # noqa: E402

import reference_routes as rr  # noqa: E402

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
NABLA = 2.0 * math.pi * RADIUS**3 / 3.0
SUBDIVISIONS = 4  # 4 * 4**4 = 1024 constant panels (verified case mesh)
KA_GRID = [round(0.05 * i, 2) for i in range(1, 41)]  # 0.05 .. 2.00
GATE = 0.03       # predeclared 3 % tolerance (T1)
GEOM_GATE = 0.02  # 2 % geometry precondition
REF_SPREAD_GATE = 0.005  # 0.5 % four-route reference spread


def _environment() -> dict:
    try:
        import scipy as _sp
        scipy_v = _sp.__version__
    except Exception:
        scipy_v = None
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy_v,
        "host": platform.node(),
    }


def run_one_ka(ka: float, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
    n_panels = len(mesh.faces)
    mesh_volume = float(mesh.volume)
    mesh_wp = float(mesh.waterplane_area)

    nu = ka / RADIUS
    omega = math.sqrt(GRAVITY * nu)
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    res = solve_radiation_3d(
        mesh=mesh, nu=nu, modes=[0, 2], density=DENSITY, gravity=GRAVITY,
        operators=ops,
    )
    norm_a = DENSITY * NABLA
    norm_b = DENSITY * omega * NABLA
    A11_bem = float(res.added_mass[0, 0]) / norm_a
    A33_bem = float(res.added_mass[1, 1]) / norm_a
    B11_bem = float(res.damping[0, 0]) / norm_b
    B33_bem = float(res.damping[1, 1]) / norm_b

    routes = rr.all_routes(ka)
    ref = routes["R1"]

    def relerr(got, refv):
        return (got - refv) / refv if refv != 0 else 0.0

    def spread(qty):
        vals = [getattr(routes[r], qty) for r in rr.ROUTES]
        m = max(vals)
        return (max(vals) - min(vals)) / abs(m) if m != 0 else 0.0

    row = {
        "ka": float(ka),
        "nu": float(nu),
        "omega": float(omega),
        "subdivisions": SUBDIVISIONS,
        "panels": n_panels,
        "chief": True,
        "mesh_volume": mesh_volume,
        "mesh_waterplane_area": mesh_wp,
        "A11_bem": A11_bem,
        "A33_bem": A33_bem,
        "B11_bem": B11_bem,
        "B33_bem": B33_bem,
        "reference": {
            r: {
                "A11": routes[r].A11, "B11": routes[r].B11,
                "A33": routes[r].A33, "B33": routes[r].B33,
            } for r in rr.ROUTES
        },
        "rel_error_A11": relerr(A11_bem, ref.A11),
        "rel_error_A33": relerr(A33_bem, ref.A33),
        "rel_error_B11": relerr(B11_bem, ref.B11),
        "rel_error_B33": relerr(B33_bem, ref.B33),
        "ref_spread_A11": spread("A11"),
        "ref_spread_A33": spread("A33"),
        "wall_seconds": time.time() - t_start,
    }
    out_path = out_dir / f"ka_{ka:04.2f}.json"
    out_path.write_text(json.dumps(row, indent=2))
    print(f"ka={ka:.2f} A11={A11_bem:.6f} (err {row['rel_error_A11']:+.3%}) "
          f"A33={A33_bem:.6f} (err {row['rel_error_A33']:+.3%}) "
          f"spread_A11={row['ref_spread_A11']:.2e} spread_A33={row['ref_spread_A33']:.2e} "
          f"wall={row['wall_seconds']:.0f}s -> {out_path.name}", flush=True)
    return row


def merge(out_dir: Path) -> dict:
    rows = []
    for p in sorted(out_dir.glob("ka_*.json")):
        rows.append(json.loads(p.read_text()))
    rows.sort(key=lambda r: r["ka"])
    if not rows:
        raise SystemExit("no per-ka rows found in " + str(out_dir))

    worst_a11 = max(rows, key=lambda r: abs(r["rel_error_A11"]))
    worst_a33 = max(rows, key=lambda r: abs(r["rel_error_A33"]))
    worst = max(abs(worst_a11["rel_error_A11"]), abs(worst_a33["rel_error_A33"]))
    g1 = worst < GATE
    worst_spread = max(max(r["ref_spread_A11"], r["ref_spread_A33"]) for r in rows)
    g3 = worst_spread < REF_SPREAD_GATE
    vol_err = max(abs(r["mesh_volume"] / NABLA - 1.0) for r in rows)
    wp_err = max(abs(r["mesh_waterplane_area"] / (math.pi * RADIUS**2) - 1.0) for r in rows)
    g2 = (vol_err < GEOM_GATE) and (wp_err < GEOM_GATE)

    worst_row = worst_a11 if abs(worst_a11["rel_error_A11"]) >= abs(worst_a33["rel_error_A33"]) else worst_a33
    verdict = {
        "case": "BEM-HULME-HEMISPHERE-RAD",
        "mission_id": 31560,
        "task": "T1 full ka range [0.05, 2.0] validation of A11/A33 vs Hulme (1982)",
        "decision": "Does the 3-D deep-water Kelvin BEM reproduce Hulme (1982) "
                    "A11/A33 to < 3 % over the full band ka in [0.05, 2.0]?",
        "gate": {
            "G1_worst_rel_error_below_3pct": {
                "criterion": "worst |rel err| of A11 and A33 (BEM vs R1) over all ka < 3 %",
                "measured": worst,
                "worst_quantity": "A11" if abs(worst_a11["rel_error_A11"]) >= abs(worst_a33["rel_error_A33"]) else "A33",
                "worst_ka": worst_row["ka"],
                "pass": bool(g1),
            },
            "G2_geometry_precondition": {
                "criterion": "|nabla_mesh/nabla - 1| < 2 % and |A_wp/(pi a^2) - 1| < 2 %",
                "measured_volume_error": vol_err,
                "measured_waterplane_error": wp_err,
                "pass": bool(g2),
            },
            "G3_reference_four_route_spread_below_0p5pct": {
                "criterion": "max pairwise relative spread among R1..R4 for A11 and A33 < 0.5 % at every ka",
                "measured": worst_spread,
                "pass": bool(g3),
            },
        },
        "verdict": "PASS" if (g1 and g2 and g3) else "FAIL",
        "out_of_gate_ka": [
            {"ka": r["ka"],
             "A11_err": r["rel_error_A11"], "A33_err": r["rel_error_A33"]}
            for r in rows
            if abs(r["rel_error_A11"]) >= GATE or abs(r["rel_error_A33"]) >= GATE
        ],
        "n_ka": len(rows),
        "ka_grid": [r["ka"] for r in rows],
        "environment": _environment(),
        "mesh": {"subdivisions": SUBDIVISIONS, "panels": rows[0]["panels"],
                 "chief": True, "radius": RADIUS},
        "normalisation": {
            "added_mass": "A / (rho * nabla), nabla = 2*pi*a^3/3 (exact)",
            "damping": "B / (rho * omega * nabla)",
            "time_convention": "exp(-i*omega*t)",
        },
        "reference": {
            "citation": "Hulme (1982) J. Fluid Mech. 121:443-463, wave-free multipole expansion",
            "primary_route": "R1 (in-repo tensorbem.analytic.hulme_hemisphere_radiation, 144 terms)",
            "routes": {
                "R1": "in-repo, 144 terms, 288-pt GL",
                "R2": "in-repo, 288 terms, 576-pt GL (truncation convergence)",
                "R3": "independent scipy implementation (lpmv Legendre, 256-pt GL, independent solve)",
                "R4": "R3 coefficients + independent 512-pt surface-integral evaluation",
            },
        },
        "rows": rows,
    }
    out_path = HERE / "ka_range_validation.json"
    out_path.write_text(json.dumps(verdict, indent=2))
    print(f"merged {len(rows)} ka -> {out_path}")
    print(f"verdict={verdict['verdict']}  G1 worst={worst:.4%} (gate {GATE:.0%})  "
          f"G2 vol={vol_err:.3%} wp={wp_err:.3%}  G3 spread={worst_spread:.2e} (gate {REF_SPREAD_GATE:.1%})")
    return verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ka", type=float, help="single ka to run")
    ap.add_argument("--shard", type=int, help="shard index (0-based) into KA_GRID")
    ap.add_argument("--shards", type=int, default=1, help="total shards (with --shard)")
    ap.add_argument("--merge", action="store_true", help="merge per-ka rows into the final artefact")
    ap.add_argument("--out", default=str(HERE / "results"), help="per-ka results directory")
    args = ap.parse_args(argv)
    out_dir = Path(args.out).resolve()
    if args.merge:
        merge(out_dir)
        return 0
    if args.ka is not None:
        run_one_ka(args.ka, out_dir)
        return 0
    if args.shard is not None:
        ka = KA_GRID[args.shard % len(KA_GRID)]
        run_one_ka(ka, out_dir)
        return 0
    # default: run the whole grid sequentially (local smoke / small runs)
    for ka in KA_GRID:
        run_one_ka(ka, out_dir)
    merge(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
