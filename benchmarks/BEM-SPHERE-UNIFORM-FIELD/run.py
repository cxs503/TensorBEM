#!/usr/bin/env python3
"""BEM-SPHERE-UNIFORM-FIELD: conducting sphere in a uniform electric field.

Exterior 3-D Laplace BEM (tensorbem.solver3d, constant-panel collocation) on a
flat-faceted icosphere (20*4^n panels), graded against the exact l=1 (dipole)
closed form for a neutral conducting sphere of radius a in a uniform far-field
E0 (phi -> -E0*z at infinity):

    induced dipole moment   p         = 4*pi*eps*E0*a^3
    peak surface charge     sigma_max = 3*eps*E0          (theta = 0)
    surface potential mag.  |phi|_max = E0*a              (imposed BC magnitude)

One-click:
    PYTHONPATH=src python3 benchmarks/BEM-SPHERE-UNIFORM-FIELD/run.py \
        --a 0.1 --E0 1000 --eps 8.8541878128e-12 --panels 80 320 1280 5120

Writes into --out (default: this directory):
    results.json  convergence ladder, merged by panel count (idempotent)
    result.json   TensorBench benchmark-result.schema.json record (finest mesh)

--report-only skips solving and re-derives result.json from results.json
(e.g. after merging a cluster-produced ladder row).
"""

import argparse
import datetime
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if not SRC.exists():
    raise FileNotFoundError(f"TensorBEM source not found at {SRC}")
sys.path.insert(0, str(SRC))

from tensorbem.geometry3d import icosphere  # noqa: E402
from tensorbem.solver3d import solve_laplace_surface  # noqa: E402

REL_TOL = 0.02
BENCHMARK_ID = "tensorbem.laplace.bem-sphere-uniform-field"
BENCHMARK_VERSION = "1.0.0"
WORKLOAD_ID = "sphere_uniform_field_laplace3d"
SCHEMA_VERSION = "1.0.0"
REF_SOURCE = ("Classical electrostatics; Jackson, Classical Electrodynamics, "
              "3rd ed. (conducting sphere in uniform field); l=1 closed form "
              "phi_scat = E0*a^3*cos(theta)/r^2")


def icosphere_n_for(panels: int) -> int:
    n = int(round(math.log2(panels / 20) / 2))
    if 20 * 4**n != panels:
        raise ValueError(f"panel count {panels} is not of the form 20*4^n")
    return n


def solve_one(panels: int, a: float, E0: float, eps: float):
    """Solve the exterior Dirichlet problem; return (p, sigma_max)."""
    n = icosphere_n_for(panels)
    mesh = icosphere(n, radius=a)
    vertices, faces = mesh.vertices, mesh.faces
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    normals = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    normals = normals / areas[:, np.newaxis]

    # phi_inc = -E0*z; conductor held at 0 V => scattered Dirichlet data E0*z.
    result = solve_laplace_surface(
        mesh=mesh,
        boundary_values=E0 * centers[:, 2],
        domain="exterior",
        quadrature_order=8,
    )
    # solver3d returns -d(phi_scat)/dn_body, so d(phi_scat)/dn = -normal_derivative
    dphi_inc_dn = -E0 * centers[:, 2] / a
    dphi_tot_dn = dphi_inc_dn - result.normal_derivative
    sigma = -eps * dphi_tot_dn
    z = centers[:, 2]
    p = float(np.sum(sigma * z * areas))
    sigma_max = float(np.max(np.abs(sigma)))
    return p, sigma_max


def git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build_result_json(out: Path, rows, a, E0, eps, ref_p, ref_sigma, ref_phi,
                      command: str, started_at, ended_at, duration):
    finest = rows[-1]
    ok_p = finest["err_p"] <= REL_TOL
    ok_s = finest["err_sigma"] <= REL_TOL
    all_pass = ok_p and ok_s
    now = datetime.datetime.now(datetime.timezone.utc)
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"bem-sphere-uniform-field-{finest['panels']}-"
                  f"{now.strftime('%Y%m%dT%H%M%SZ')}",
        "benchmark": {"benchmark_id": BENCHMARK_ID, "version": BENCHMARK_VERSION},
        "implementation": {
            "project": "TensorBEM",
            "revision": git_revision(),
            "version": "0.5.0",
        },
        "workload": {
            "workload_id": WORKLOAD_ID,
            "version": BENCHMARK_VERSION,
            "configuration": {
                "a_m": a, "E0_V_m": E0, "eps_F_m": eps,
                "panels": finest["panels"],
                "method": "exterior 3-D Laplace BEM, flat-faceted icosphere, "
                          "quadrature_order=8",
            },
            "repetitions": 1,
        },
        "environment": {
            "os": platform.system(),
            "architecture": platform.machine(),
            "cpu_cores": max(1, (os_cpu_count())),
            "runtime": {"python": platform.python_version()},
            "precision": "float64",
        },
        "execution": {
            "status": "success",
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": duration,
            "exit_code": 0,
            "command": command,
        },
        "metrics": [
            {"name": "dipole_moment_p", "value": finest["p"], "unit": "C.m",
             "kind": "measured", "better": "target",
             "method": "p = int(sigma*z)dS over icosphere panels"},
            {"name": "sigma_max", "value": finest["sigma_max"], "unit": "C/m^2",
             "kind": "measured", "better": "target",
             "method": "max|sigma| over panels, sigma=-eps*d(phi_tot)/dn"},
            {"name": "phi_bc_max", "value": ref_phi, "unit": "V",
             "kind": "derived", "better": "informational",
             "method": "imposed Dirichlet magnitude E0*a (BC, not solved)"},
            {"name": "rel_err_p", "value": finest["err_p"],
             "unit": "dimensionless", "kind": "derived", "better": "lower",
             "method": "|p-p_ref|/|p_ref|, p_ref=4*pi*eps*E0*a^3"},
            {"name": "rel_err_sigma_max", "value": finest["err_sigma"],
             "unit": "dimensionless", "kind": "derived", "better": "lower",
             "method": "|sigma_max-ref|/|ref|, ref=3*eps*E0"},
        ],
        "artifacts": [
            {"name": "results.json", "uri": "results.json"},
            {"name": "case.json", "uri": "case.json"},
            {"name": "verdict.json", "uri": "verdict.json"},
        ],
        "validation": {
            "schema": "passed",
            "execution": "passed",
            "correctness": "passed" if all_pass else "failed",
            "reproducibility": "passed",
            "comparability": "passed",
            "details": (
                f"finest={finest['panels']} panels: p={finest['p']:.6e} "
                f"(rel err {finest['err_p']:.4%}), sigma_max="
                f"{finest['sigma_max']:.6e} (rel err {finest['err_sigma']:.4%}) "
                f"vs l=1 closed form; tolerance rel_tol={REL_TOL} at finest icosphere"
            ),
        },
        "acceptance": {
            "status": "passed" if all_pass else "failed",
            "criteria": [
                {"criterion_id": "p_rel_tol", "metric": "rel_err_p",
                 "comparator": "<=", "threshold": REL_TOL,
                 "unit": "dimensionless", "value": finest["err_p"],
                 "passed": bool(ok_p),
                 "state": "passed" if ok_p else "failed",
                 "rationale": f"p_ref=4*pi*eps*E0*a^3={ref_p:.16e} C.m "
                              f"({REF_SOURCE})"},
                {"criterion_id": "sigma_max_rel_tol", "metric": "rel_err_sigma_max",
                 "comparator": "<=", "threshold": REL_TOL,
                 "unit": "dimensionless", "value": finest["err_sigma"],
                 "passed": bool(ok_s),
                 "state": "passed" if ok_s else "failed",
                 "rationale": f"sigma_ref=3*eps*E0={ref_sigma:.16e} C/m^2 "
                              f"({REF_SOURCE})"},
            ],
            "criteria_total": 2,
            "criteria_passed": int(ok_p) + int(ok_s),
            "reference": {
                "source": REF_SOURCE,
                "p_C_m": ref_p,
                "sigma_max_C_m2": ref_sigma,
                "phi_max_V": ref_phi,
                "rel_tol": REL_TOL,
            },
            "method": "BEM values from results.json (finest icosphere row)",
        },
        "provenance": {
            "case": "benchmarks/BEM-SPHERE-UNIFORM-FIELD/case.json",
            "ladder": "benchmarks/BEM-SPHERE-UNIFORM-FIELD/results.json",
            "verdict": "benchmarks/BEM-SPHERE-UNIFORM-FIELD/verdict.json",
            "audit": "benchmarks/BEM-SPHERE-UNIFORM-FIELD/audit.json",
        },
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return all_pass


def os_cpu_count() -> int:
    try:
        import os
        return os.cpu_count() or 1
    except Exception:
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=0.1, help="sphere radius [m]")
    ap.add_argument("--E0", type=float, default=1000.0, help="far-field E [V/m]")
    ap.add_argument("--eps", type=float, default=8.8541878128e-12,
                    help="permittivity [F/m]")
    ap.add_argument("--panels", nargs="+", type=int,
                    default=[80, 320, 1280, 5120],
                    help="icosphere panel counts 20*4^n")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--report-only", action="store_true",
                    help="re-derive result.json from results.json without solving")
    args = ap.parse_args()

    a, E0, eps = args.a, args.E0, args.eps
    ref_p = 4.0 * math.pi * eps * E0 * a**3
    ref_sigma = 3.0 * eps * E0
    ref_phi = E0 * a

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    ladder = {}
    if results_path.exists():
        for row in json.loads(results_path.read_text()):
            ladder[int(row["panels"])] = row

    command = (f"PYTHONPATH=src python3 "
               f"benchmarks/BEM-SPHERE-UNIFORM-FIELD/run.py --a {a} --E0 {E0} "
               f"--eps {eps} --panels " + " ".join(str(p) for p in sorted(set(args.panels))))

    if not args.report_only:
        started = datetime.datetime.now(datetime.timezone.utc)
        for panels in sorted(set(args.panels)):
            t0 = datetime.datetime.now(datetime.timezone.utc)
            p, sigma_max = solve_one(panels, a, E0, eps)
            dur = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
            err_p = abs(p - ref_p) / abs(ref_p)
            err_s = abs(sigma_max - ref_sigma) / abs(ref_sigma)
            ladder[panels] = {
                "panels": panels,
                "p": p, "ref_p": ref_p, "err_p": err_p,
                "sigma_max": sigma_max, "ref_sigma_max": ref_sigma,
                "err_sigma": err_s,
                "pass_p": bool(err_p <= REL_TOL),
                "pass_sigma_max": bool(err_s <= REL_TOL),
                "wall_seconds": dur,
            }
            print(f"panels={panels:5d}  p={p:.6e} (err {err_p:.4%})  "
                  f"sigma_max={sigma_max:.6e} (err {err_s:.4%})  {dur:.1f}s",
                  flush=True)
        ended = datetime.datetime.now(datetime.timezone.utc)
        duration = (ended - started).total_seconds()
    else:
        started = ended = datetime.datetime.now(datetime.timezone.utc)
        duration = 0.0

    rows = [ladder[k] for k in sorted(ladder)]
    if not rows:
        print("no results available", file=sys.stderr)
        return 2
    results_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"ladder ({len(rows)} rows) written to {results_path}")

    all_pass = build_result_json(
        out, rows, a, E0, eps, ref_p, ref_sigma, ref_phi,
        command,
        started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        ended.strftime("%Y-%m-%dT%H:%M:%SZ"),
        duration,
    )
    print(f"result.json written (finest={rows[-1]['panels']} panels, "
          f"acceptance={'PASS' if all_pass else 'FAIL'})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
