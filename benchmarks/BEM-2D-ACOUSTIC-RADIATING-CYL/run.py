#!/usr/bin/env python3
"""BEM-2D-ACOUSTIC-RADIATING-CYL -- 2-D translating-cylinder dipole radiation.

A circular cylinder of radius ``a`` in a 2-D unbounded acoustic medium
translates harmonically (time convention ``exp(-i omega t)``) with velocity
amplitude ``U`` along ``x``.  The boundary condition is the prescribed
outward normal velocity

    dphi/dn = U cos(theta)          on r = a,

and the exact outgoing solution is the ``n = 1`` Hankel channel

    phi(r, theta) = A H_1^(1)(k r) cos(theta),
    A = U / (k H_1^(1)'(k a)).

The exterior Neumann Helmholtz BIE in the direct total-potential form is

    (1/2 I - H_k) phi = - S_k q,    q = U cos(theta_j) at panel centres,

with Schenck CHIEF interior null-field equations

    H_k^int phi - S_k^int q = 0     at chief points,

assembled with ``tensorbem.helmholtz.assemble_helmholtz_double_layer`` /
``assemble_helmholtz_single_layer`` on a flat-faceted circle
(``tensorbem.geometry.regular_polygon``).  Off-boundary field probes use the
exterior representation

    phi(x) = H_k(x) phi - S_k(x) q,   x outside the cylinder.

The reference point (a, 0) is a polygon vertex (not a collocation point), so
the BEM value there is recovered by evaluating the exterior representation at
``(a (1 + 1e-6), 0)`` (the potential is continuous across the boundary).

Reference: exact Hankel solution above, independently re-computed with
scipy.special (see case.json reference_check).

Reproduce:
    PYTHONPATH=src python3 benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/run.py \
        --a 0.1 --ka 1.0 --panels 128 256 512 1024 \
        --json benchmarks/BEM-2D-ACOUSTIC-RADIATING-CYL/results.json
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
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.helmholtz import (  # noqa: E402
    assemble_helmholtz_double_layer,
    assemble_helmholtz_single_layer,
    default_chief_points,
)


def _json_default(obj):
    """JSON encoder for numpy/complex scalars (complex -> {re, im})."""
    if isinstance(obj, (complex, np.complex128)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, (np.float64, np.int64, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


PROBE_ANGLES_DEG = (0.0, 45.0, 90.0, 180.0)
PROBE_RINGS = (3.0, 5.0)  # r/a
A0_OFFSET = 1.0e-6  # evaluate the reference point (a,0) just outside the boundary


def exact_phi(k: float, a: float, r, theta, U: float = 1.0) -> np.ndarray:
    """Exact dipole field ``A H_1^(1)(k r) cos(theta)`` (vectorised)."""
    from scipy.special import jv, yv

    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    ka = k * a
    h1_ka = jv(1, ka) + 1j * yv(1, ka)
    h1p_ka = (jv(0, ka) + 1j * yv(0, ka) - (jv(2, ka) + 1j * yv(2, ka))) / 2.0
    amp = U / (k * h1p_ka)
    h1_kr = jv(1, k * r) + 1j * yv(1, k * r)
    return amp * h1_kr * np.cos(theta)


def solve_radiation(
    panels: int, a: float, k: float, U: float, panel_nodes: int
) -> dict:
    """One mesh level: solve (1/2 I - H_k) phi = -S_k q with CHIEF."""
    mesh = regular_polygon(panels, a)
    n = mesh.panel_count
    h_boundary = assemble_helmholtz_double_layer(mesh, k, panel_nodes=panel_nodes)
    s_boundary = assemble_helmholtz_single_layer(mesh, k, panel_nodes=panel_nodes)
    theta = np.arctan2(mesh.centers[:, 1], mesh.centers[:, 0])
    q = U * np.cos(theta)

    chief = default_chief_points(mesh, count=5)
    h_chief = assemble_helmholtz_double_layer(mesh, k, targets=chief, panel_nodes=panel_nodes)
    s_chief = assemble_helmholtz_single_layer(mesh, k, targets=chief, panel_nodes=panel_nodes)

    boundary_system = 0.5 * np.eye(n, dtype=np.complex128) - h_boundary
    augmented = np.vstack((boundary_system, h_chief))
    rhs = np.concatenate((-s_boundary @ q, s_chief @ q))
    phi, *_ = np.linalg.lstsq(augmented, rhs, rcond=None)

    chief_res = h_chief @ phi - s_chief @ q
    boundary_res = boundary_system @ phi + s_boundary @ q
    return {
        "mesh": mesh,
        "theta": theta,
        "q": q,
        "phi": phi,
        "condition_number": float(np.linalg.cond(augmented)),
        "boundary_relative_residual": float(
            np.linalg.norm(boundary_res) / max(np.linalg.norm(s_boundary @ q), 1.0e-300)
        ),
        "chief_relative_residual": float(
            np.linalg.norm(chief_res) / max(np.linalg.norm(s_chief @ q), 1.0e-300)
        ),
    }


def field_at_probes(
    mesh, k: float, phi: np.ndarray, q: np.ndarray,
    probes: np.ndarray, panel_nodes: int,
) -> np.ndarray:
    """Exterior potential ``phi(x) = H_k(x) phi - S_k(x) q`` at ``probes``."""
    h_far = assemble_helmholtz_double_layer(mesh, k, targets=probes, panel_nodes=panel_nodes)
    s_far = assemble_helmholtz_single_layer(mesh, k, targets=probes, panel_nodes=panel_nodes)
    return h_far @ phi - s_far @ q


def surface_metrics(sol: dict, k: float, a: float, U: float, panel_nodes: int) -> dict:
    """Complex surface potential vs exact: L2 rel error + reference point (a,0).

    The L2 error compares the BEM at the panel centres against the exact
    solution at the same points.  The reference point (a, 0) is a polygon
    vertex, so the BEM value there is the exterior representation evaluated at
    ``(a (1 + A0_OFFSET), 0)`` and compared against the exact value at (a, 0).
    """
    r = np.linalg.norm(sol["mesh"].centers, axis=1)
    phi_ex = exact_phi(k, a, r, sol["theta"], U)
    l2_rel = float(np.linalg.norm(sol["phi"] - phi_ex) / np.linalg.norm(phi_ex))

    x_a0 = np.array([[a * (1.0 + A0_OFFSET), 0.0]])
    phi_a0_bem = complex(field_at_probes(
        sol["mesh"], k, sol["phi"], sol["q"], x_a0, panel_nodes
    )[0])
    phi_a0_ex = complex(exact_phi(k, a, a, 0.0, U)[()])
    return {
        "l2_rel_error": l2_rel,
        "phi_a0_bem": phi_a0_bem,
        "phi_a0_exact": phi_a0_ex,
        "abs_phi_a0_bem": float(abs(phi_a0_bem)),
        "abs_phi_a0_exact": float(abs(phi_a0_ex)),
        "abs_phi_a0_rel_error": float(abs(abs(phi_a0_bem) - abs(phi_a0_ex)) / abs(phi_a0_ex)),
        "phase_a0_bem_deg": float(np.degrees(np.angle(phi_a0_bem))),
        "phase_a0_exact_deg": float(np.degrees(np.angle(phi_a0_ex))),
        "phase_a0_error_deg": float(
            np.degrees(np.angle(phi_a0_bem)) - np.degrees(np.angle(phi_a0_ex))
        ),
    }


def probe_metrics(sol: dict, k: float, a: float, U: float, panel_nodes: int) -> list[dict]:
    """Field probes at r = 3a, 5a and theta = 0, 45, 90, 180 deg.

    Non-node probes (theta = 0, 45, 180) are graded by the relative error
    ``|phi_bem - phi_exact| / |phi_exact|``.  The theta = 90 deg probe is the
    exact directivity node (reference 0), so its "error" is the symmetry
    ratio ``|phi_bem(90 deg)| / |phi_bem(0 deg)|`` on the same ring, which
    must be ~0 for the l=1 dipole field.
    """
    rows = []
    for ring in PROBE_RINGS:
        r = ring * a
        angles = np.deg2rad(np.array(PROBE_ANGLES_DEG))
        probes = np.column_stack((r * np.cos(angles), r * np.sin(angles)))
        phi_bem = field_at_probes(sol["mesh"], k, sol["phi"], sol["q"], probes, panel_nodes)
        phi_ex = exact_phi(k, a, np.full_like(angles, r), angles, U)
        peak = max(abs(phi_bem[0]), 1.0e-300)  # |phi_bem(0 deg)| on this ring
        for deg, g, e in zip(PROBE_ANGLES_DEG, phi_bem, phi_ex):
            if deg == 90.0:
                rel = float(abs(g) / peak)  # node: symmetry ratio (ref = 0)
            else:
                rel = float(abs(g - e) / abs(e))
            rows.append(
                {
                    "r_over_a": ring,
                    "theta_deg": deg,
                    "phi_bem": complex(g),
                    "phi_exact": complex(e),
                    "abs_phi_bem": float(abs(g)),
                    "abs_phi_exact": float(abs(e)),
                    "rel_error": rel,
                    "abs_error": float(abs(g - e)),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.1, help="cylinder radius [m]")
    parser.add_argument("--ka", type=float, default=1.0, help="dimensionless wavenumber ka")
    parser.add_argument(
        "--panels", type=int, nargs="+", default=[128, 256, 512, 1024],
        help="mesh panel counts (ladder)",
    )
    parser.add_argument("--panel-nodes", type=int, default=12, help="Gauss nodes per panel")
    parser.add_argument("--json", default=str(HERE / "results.json"))
    args = parser.parse_args()

    a = args.a
    k = args.ka / a
    U = 1.0
    ladder_panels = sorted(set(args.panels))

    case = json.loads((HERE / "case.json").read_text())
    ref_abs_phi_a0 = case["ref"][0]["value"]
    ref_phase_a0 = case["ref"][1]["value"]

    t_start = time.perf_counter()
    ladder = []
    for n_panels in ladder_panels:
        t0 = time.perf_counter()
        sol = solve_radiation(n_panels, a, k, U, args.panel_nodes)
        surf = surface_metrics(sol, k, a, U, args.panel_nodes)
        probes = probe_metrics(sol, k, a, U, args.panel_nodes)
        ladder.append(
            {
                "panels": int(n_panels),
                "wall_seconds": time.perf_counter() - t0,
                "condition_number": sol["condition_number"],
                "boundary_relative_residual": sol["boundary_relative_residual"],
                "chief_relative_residual": sol["chief_relative_residual"],
                "surface_l2_rel_error": surf["l2_rel_error"],
                "surface": surf,
                "probes": probes,
            }
        )
    wall = time.perf_counter() - t_start

    # Graded level per spec tolerance: 512 panels (or finest available).
    graded_level = next(
        (row for row in ladder if row["panels"] == 512), ladder[-1]
    )
    graded_errors = [graded_level["surface_l2_rel_error"]]
    graded_errors += [p["rel_error"] for p in graded_level["probes"]]
    worst = max(graded_errors)
    tol = float(case["tolerance"]["rel_tol"])
    verdict = "PASS" if worst <= tol else "FAIL"

    # Convergence order from the last three ladder levels (h ~ 1/N).
    orders = []
    for i in range(2, len(ladder)):
        e_hi = ladder[i]["surface_l2_rel_error"]
        e_lo = ladder[i - 1]["surface_l2_rel_error"]
        if e_hi > 0.0 and e_lo > 0.0:
            orders.append(
                math.log(e_lo / e_hi)
                / math.log(ladder[i]["panels"] / ladder[i - 1]["panels"])
            )

    # Directivity node check: |phi(r, 90 deg)| must be ~0 (exact node).
    node_rows = [p for p in graded_level["probes"] if p["theta_deg"] == 90.0]
    node_max_abs = max(p["abs_phi_bem"] for p in node_rows)

    results = {
        "case": case["code"],
        "verdict": verdict,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "params": {
            "a_m": a,
            "ka": args.ka,
            "k_rad_m": k,
            "U_m_s": U,
            "rho_kg_m3": case["params"]["rho_kg_m3"],
            "c_m_s": case["params"]["c_m_s"],
            "panel_nodes": args.panel_nodes,
            "chief_points": "default_chief_points(mesh, count=5)",
        },
        "reference": {
            "abs_phi_a0": ref_abs_phi_a0,
            "phase_a0_deg": ref_phase_a0,
            "phi_a0_complex": {"re": -0.0622212837, "im": -0.0738796559},
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "tolerance": case["tolerance"],
        "graded_level_panels": graded_level["panels"],
        "graded_errors": graded_errors,
        "worst_graded_rel_error": worst,
        "ladder": ladder,
        "convergence_order_last3": orders,
        "directivity_node_90deg_max_abs": node_max_abs,
    }
    out = Path(args.json)
    out.write_text(json.dumps(results, indent=2, default=_json_default) + "\n")
    print(json.dumps(
        {
            "verdict": verdict,
            "graded_level_panels": graded_level["panels"],
            "surface_l2_rel_error": graded_level["surface_l2_rel_error"],
            "abs_phi_a0_rel_error": graded_level["surface"]["abs_phi_a0_rel_error"],
            "phase_a0_error_deg": graded_level["surface"]["phase_a0_error_deg"],
            "worst_graded_rel_error": worst,
            "rel_tol": tol,
            "wall_seconds": wall,
            "results": str(out),
        },
        indent=2,
        default=_json_default,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
