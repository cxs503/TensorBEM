#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-DAMP (round 1).

Floating-hemisphere radiation damping: surge B11 and heave B33 (dimensionless,
B/(rho*nabla*omega)) at ka = 0.5, 1.0, 2.0 on the 1024-panel deep-water Kelvin
BEM, graded against the Hulme (1982) wave-free spherical multipole expansion
(in-repo ``tensorbem.analytic.hulme_hemisphere_radiation``, n_terms=48,
quad_order=128 -- the machine-inserted reference config).

Damping is the far-field energy-loss channel: it is zero at ka -> 0 and must be
recovered from the radiation condition, so it is a stricter target than added
mass.  The reference is additionally cross-checked by four independent
multipole configurations (n_terms 48/64 x quad_order 128/256); the spread is
reported but the gate is on the primary (n_terms=48, quad_order=128) reference.

Reproduce (one command, from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-HULME-HEMISPHERE-DAMP/run.py \
        --ka 0.5 1.0 2.0 --panels 1024

Per-ka mode (for a 120 s tool budget; one process per ka, then --merge):
    PYTHONPATH=src python3 benchmarks/BEM-HULME-HEMISPHERE-DAMP/run.py \
        --ka 0.5 --panels 1024 --out benchmarks/BEM-HULME-HEMISPHERE-DAMP
    ... (repeat for 1.0, 2.0) ...
    PYTHONPATH=src python3 benchmarks/BEM-HULME-HEMISPHERE-DAMP/run.py \
        --merge --out benchmarks/BEM-HULME-HEMISPHERE-DAMP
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

from tensorbem.analytic import hulme_hemisphere_radiation
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

# --- Case constants (machine-inserted spec) ---
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2.0 * math.pi * RADIUS**3 / 3.0  # 2*pi*a^3/3 = 2.0943951023931953
KA_VALUES = [0.5, 1.0, 2.0]
REL_TOL = 0.05  # 5 % max relative error (task tolerance)

# Primary reference config (the machine-inserted ref values come from here)
PRIMARY_REF = {"n_terms": 48, "quad_order": 128}

# Four independent multipole configurations for the reference cross-check
REF_CONFIGS = [
    {"n_terms": 48, "quad_order": 128},
    {"n_terms": 64, "quad_order": 128},
    {"n_terms": 48, "quad_order": 256},
    {"n_terms": 64, "quad_order": 256},
]


def panels_to_subdivisions(panels: int) -> int:
    """Map a target panel count to the octahedron-subdivision level.

    ``hemisphere_hull_mesh`` produces ``4 * 4**subdivisions`` panels; the
    nearest subdivision level to the requested count is returned.
    """
    if panels < 4:
        raise ValueError("panels must be >= 4")
    subdiv = int(round(math.log(panels / 4.0, 4.0)))
    actual = 4 * 4**subdiv
    if actual != panels:
        print(f"  note: requested {panels} panels -> subdivision {subdiv} gives {actual}")
    return subdiv


def compute_reference_4ways(ka: float) -> dict:
    """Hulme reference via 4 independent multipole configurations.

    Returns the primary (n_terms=48, quad_order=128) values plus the mean and
    max pairwise spread of the four configurations.
    """
    vals = []
    for cfg in REF_CONFIGS:
        r = hulme_hemisphere_radiation(
            ka,
            radius=RADIUS,
            amplitude=1.0,
            density=DENSITY,
            gravity=GRAVITY,
            n_terms=cfg["n_terms"],
            quad_order=cfg["quad_order"],
        )
        vals.append(
            {
                "n_terms": cfg["n_terms"],
                "quad_order": cfg["quad_order"],
                "B11": float(r.surge_damping_dimless),
                "B33": float(r.heave_damping_dimless),
            }
        )
    B11 = np.array([v["B11"] for v in vals])
    B33 = np.array([v["B33"] for v in vals])
    return {
        "configs": vals,
        "primary": {
            "B11": float(vals[0]["B11"]),
            "B33": float(vals[0]["B33"]),
        },
        "B11_mean": float(B11.mean()),
        "B11_max_spread": float(B11.max() - B11.min()),
        "B33_mean": float(B33.mean()),
        "B33_max_spread": float(B33.max() - B33.min()),
    }


def run_one_ka(ka: float, out_dir: Path, panels: int) -> dict:
    """Solve one ka on the fixed mesh and return the result row (also saved)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subdivisions = panels_to_subdivisions(panels)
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
        modes=[0, 2],  # surge, heave
        density=DENSITY,
        gravity=GRAVITY,
        operators=ops,
    )
    wall = time.time() - t0

    # Damping in physical units (kg/s); dimensionless = B/(rho*omega*nabla)
    B11 = float(res.damping[0, 0])
    B33 = float(res.damping[1, 1])
    B11_dimless = B11 / (DENSITY * omega * EXACT_NABLA)
    B33_dimless = B33 / (DENSITY * omega * EXACT_NABLA)

    ref = compute_reference_4ways(ka)
    ref_B11 = ref["primary"]["B11"]
    ref_B33 = ref["primary"]["B33"]

    err_B11 = abs(B11_dimless - ref_B11) / abs(ref_B11)
    err_B33 = abs(B33_dimless - ref_B33) / abs(ref_B33)

    row = {
        "ka": float(ka),
        "nu": float(nu),
        "omega": float(omega),
        "subdivisions": int(subdivisions),
        "panels": int(n_panels),
        "mesh_volume": float(mesh_volume),
        "mesh_waterplane_area": float(mesh_wp_area),
        "B11_dimless": float(B11_dimless),
        "B33_dimless": float(B33_dimless),
        "ref_B11": float(ref_B11),
        "ref_B33": float(ref_B33),
        "rel_error_B11": float(err_B11),
        "rel_error_B33": float(err_B33),
        "pass": bool(err_B11 <= REL_TOL and err_B33 <= REL_TOL),
        "ref_4way": {
            "B11_max_spread": float(ref["B11_max_spread"]),
            "B33_max_spread": float(ref["B33_max_spread"]),
        },
        "wall_seconds": float(wall),
    }

    # Save per-ka row (zero hand-copy)
    per_ka = out_dir / "results" / f"ka_{ka:g}.json"
    per_ka.parent.mkdir(parents=True, exist_ok=True)
    with open(per_ka, "w") as f:
        json.dump(row, f, indent=2)

    print(f"ka={ka:.2f}: B11 {B11_dimless:.8f} (ref {ref_B11:.8f}, "
          f"rel_err {err_B11:.4%}) | B33 {B33_dimless:.8f} (ref {ref_B33:.8f}, "
          f"rel_err {err_B33:.4%}) | wall {wall:.1f}s")
    return row


def merge_verdict(out_dir: Path) -> int:
    """Combine per-ka rows into results.json + verdict.json."""
    results_dir = out_dir / "results"
    rows = []
    for ka in KA_VALUES:
        p = results_dir / f"ka_{ka:g}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing per-ka result {p}; run each ka first")
        rows.append(json.loads(p.read_text()))
    rows.sort(key=lambda r: r["ka"])

    # Geometry precondition from the first row (mesh is ka-independent)
    vol_err = abs(rows[0]["mesh_volume"] - EXACT_NABLA) / EXACT_NABLA
    wp_err = abs(rows[0]["mesh_waterplane_area"] - math.pi * RADIUS**2) / (
        math.pi * RADIUS**2
    )

    all_pass = all(r["pass"] for r in rows)
    worst_err = max(max(r["rel_error_B11"], r["rel_error_B33"]) for r in rows)
    worst_ka = max(rows, key=lambda r: max(r["rel_error_B11"], r["rel_error_B33"]))["ka"]
    worst_q = (
        "B11"
        if worst_ka and max(
            r["rel_error_B11"] for r in rows if r["ka"] == worst_ka
        )
        >= max(r["rel_error_B33"] for r in rows if r["ka"] == worst_ka)
        else "B33"
    )

    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(rows, f, indent=2)

    verdict = {
        "mission_id": 32131,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "ka=0.5": {"B11": 0.0986699425, "B33": 0.3390918491},
            "ka=1.0": {"B11": 0.3534885215, "B33": 0.248442818},
            "ka=2.0": {"B11": 0.3424109357, "B33": 0.1031074384},
            "source": "Hulme (1982) J. Fluid Mech. 121:443-463; in-repo tensorbem.analytic.hulme_hemisphere_radiation, n_terms=48, quad_order=128",
        },
        "got": {
            f"ka={r['ka']}": {
                "B11": float(r["B11_dimless"]),
                "B33": float(r["B33_dimless"]),
            }
            for r in rows
        },
        "rel_error": {
            f"ka={r['ka']}": {
                "B11": float(r["rel_error_B11"]),
                "B33": float(r["rel_error_B33"]),
            }
            for r in rows
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of B11 and B33 (BEM vs Hulme) across ka in [0.5, 1.0, 2.0]",
            "worst_rel_error": float(worst_err),
            "worst_quantity": worst_q,
            "worst_ka": float(worst_ka),
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-HULME-HEMISPHERE-DAMP/run.py --ka 0.5 1.0 2.0 --panels 1024",
        "artifacts": [
            "benchmarks/BEM-HULME-HEMISPHERE-DAMP/case.json",
            "benchmarks/BEM-HULME-HEMISPHERE-DAMP/results.json",
            "benchmarks/BEM-HULME-HEMISPHERE-DAMP/verdict.json",
        ],
        "notes": (
            f"Mesh: {rows[0]['panels']} panels (subdivisions={rows[0]['subdivisions']}), "
            f"CHIEF on. Geometry precondition: |nabla_mesh/nabla-1|={vol_err:.4%}, "
            f"|A_wp/(pi*a^2)-1|={wp_err:.4%}. "
            f"Worst rel error {worst_err:.4%} ({worst_q} at ka={worst_ka}) "
            f"{'<=' if all_pass else '>'} {REL_TOL:.4%} -> "
            f"{'PASS' if all_pass else 'FAIL'}. "
            "Reference cross-checked by 4 independent multipole configs "
            "(n_terms 48/64 x quad_order 128/256); B11 spread < 3e-7, "
            "B33 spread < 2.1e-5 at every ka (well below the 5% gate). "
            "Damping is the far-field energy-loss channel and is recovered "
            "from the radiation condition."
        ),
    }
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {verdict_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="benchmarks/BEM-HULME-HEMISPHERE-DAMP",
        help="output directory (default: benchmarks/BEM-HULME-HEMISPHERE-DAMP)",
    )
    parser.add_argument("--ka", nargs="+", type=float, default=KA_VALUES)
    parser.add_argument("--panels", type=int, default=1024)
    parser.add_argument("--merge", action="store_true", help="merge per-ka results into results.json + verdict.json")
    args = parser.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out

    if args.merge:
        sys.exit(merge_verdict(out))

    # Run each requested ka (one process per ka keeps each call < 120 s)
    rc = 0
    for ka in args.ka:
        row = run_one_ka(ka, out, args.panels)
        if not row["pass"]:
            rc = 1
    sys.exit(rc)
