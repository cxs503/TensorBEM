#!/usr/bin/env python3
"""BEM-2D-ACOUSTIC-CYL -- 2-D rigid cylinder acoustic scattering.

Exterior Helmholtz BEM for a rigid (Neumann, dp/dn = 0) circular cylinder of
radius ``a`` in a 2-D plane wave of wavenumber ``k`` propagating along +x.
The direct total-potential double-layer formulation of
``tensorbem.helmholtz.solve_helmholtz_diffraction``

    (1/2 I - H_k) varphi = varphi_I,   varphi_I = exp(i k x),

with CHIEF interior null-field points (``chief_points="auto"``) is solved on a
flat-faceted circle (``tensorbem.geometry.regular_polygon``).  The scattered
field at any exterior point ``x`` is the double-layer potential

    varphi_s(x) = int_Gamma varphi_s(y) dG_k(x, y)/dn_y ds,

evaluated with the same kernel assembler
(``tensorbem.helmholtz.assemble_helmholtz_double_layer``) at far-field targets.
Since pressure and potential share the same time-harmonic factor, the graded
quantity is the unit-incident-amplitude ratio ``|p_s|/p0 = |varphi_s|``.

Reference (Morse & Ingard, Theoretical Acoustics, Princeton Univ. Press,
1968, Ch. 9):

    p_s = p0 * sum_n A_n H_n^(1)(k r) e^{i n theta},
    A_n = -i^n J_n'(k a) / H_n'(k a),

independently re-computed with scipy (see case.json reference_check).

Reproduce:
    PYTHONPATH=src python3 benchmarks/BEM-2D-ACOUSTIC-CYL/run.py \
        --a 0.1 --ka 1.0 --panels 1024 \
        --json benchmarks/BEM-2D-ACOUSTIC-CYL/results.json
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
    solve_helmholtz_diffraction,
)



def _json_default(obj):
    """JSON encoder for numpy/complex scalars (complex -> {re, im})."""
    if isinstance(obj, (complex, np.complex128)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, (np.float64, np.int64, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

GRADED_ANGLES = (0.0, math.pi / 2.0, math.pi)

def far_field_pressure(
    mesh, k: float, scattered: np.ndarray, targets: np.ndarray,
    panel_nodes: int, incident_angle: float = 0.0,
) -> np.ndarray:
    """Scattered pressure ``p_s/p0`` at exterior ``targets``.

    The exterior Helmholtz representation of the scattered field is

        p_s(x) = int_Gamma [G_k(x,y) dp_s/dn(y) - p_s(y) dG_k(x,y)/dn(y)] ds

    with ``dp_s/dn = -dp_I/dn`` on the rigid boundary.  With the module's
    double-layer operator ``H_k = -int dG_k/dn ds`` (opposite sign of the
    standard double layer) this evaluates as

        p_s(x) = -int_Gamma G_k(x,y) dp_I/dn(y) ds - H_k p_s,

    i.e. a single-layer term of the incident normal derivative plus the
    double-layer term of the scattered boundary potential.
    """
    direction = np.array([math.cos(incident_angle), math.sin(incident_angle)])
    h_far = assemble_helmholtz_double_layer(
        mesh, k, targets=targets, panel_nodes=panel_nodes
    )
    s_far = assemble_helmholtz_single_layer(
        mesh, k, targets=targets, panel_nodes=panel_nodes
    )
    dphiI_dn = (
        1.0j * k * (mesh.normals @ direction)
        * np.exp(1.0j * k * (mesh.centers @ direction))
    )
    return -s_far @ dphiI_dn - h_far @ scattered


SCAN_ANGLES = 16          # angular samples for the worst-case scan
SENSITIVITY_RINGS = (5.0, 10.0, 20.0)  # r/a rings for the ring-sensitivity check


def mesh_scattered_potential(mesh, k: float, panel_nodes: int) -> np.ndarray:
    result = solve_helmholtz_diffraction(
        mesh, k, incident_angle=0.0, panel_nodes=panel_nodes, chief_points="auto"
    )
    return result.scattered_potential, result


def solve_level(panels: int, a: float, k: float, panel_nodes: int) -> dict:
    """One mesh level: solve, evaluate |p_s|/p0 at the 3 graded angles (r=10a)."""
    mesh = regular_polygon(panels, a)
    scattered, result = mesh_scattered_potential(mesh, k, panel_nodes)
    r_far = 10.0 * a
    angles = np.array(GRADED_ANGLES)
    points = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))
    ps_far = far_field_pressure(mesh, k, scattered, points, panel_nodes)

    return {
        "panels": int(panels),
        "h_max_over_a": float(np.max(mesh.lengths) / a),
        "condition_number": float(result.condition_number),
        "boundary_relative_residual": float(result.boundary_relative_residual),
        "chief_relative_residual": float(result.chief_relative_residual),
        "ps_far": [complex(v) for v in ps_far],
        "abs_ps_far": [float(abs(v)) for v in ps_far],
    }


def angle_scan(panels: int, a: float, k: float, panel_nodes: int) -> list[dict]:
    """|p_s|/p0 on SCAN_ANGLES directions at r=10a, graded vs the Hankel series."""
    mesh = regular_polygon(panels, a)
    scattered, _ = mesh_scattered_potential(mesh, k, panel_nodes)
    r_far = 10.0 * a
    angles = np.linspace(0.0, 2.0 * math.pi, SCAN_ANGLES, endpoint=False)
    points = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))
    ps_far = far_field_pressure(mesh, k, scattered, points, panel_nodes)
    ref = hankel_series(k, a, r_far, angles)
    return [
        {
            "theta_rad": float(th),
            "abs_ps_bem": float(abs(g)),
            "abs_ps_ref": float(abs(r)),
            "rel_error": float(abs(abs(g) - abs(r)) / abs(r)),
        }
        for th, g, r in zip(angles, ps_far, ref)
    ]


def ring_sensitivity(panels: int, a: float, k: float, panel_nodes: int) -> list[dict]:
    """Worst-of-3-angles |p_s|/p0 at rings r/a = 5, 10, 20 (same BEM solution)."""
    mesh = regular_polygon(panels, a)
    scattered, _ = mesh_scattered_potential(mesh, k, panel_nodes)
    out = []
    for ring in SENSITIVITY_RINGS:
        r_far = ring * a
        angles = np.array(GRADED_ANGLES)
        points = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))
        ps_far = far_field_pressure(mesh, k, scattered, points, panel_nodes)
        ref = hankel_series(k, a, r_far, angles)
        rel = [float(abs(abs(g) - abs(r)) / abs(r)) for g, r in zip(ps_far, ref)]
        out.append(
            {
                "ring_radius_over_a": ring,
                "abs_ps_far": [float(abs(v)) for v in ps_far],
                "rel_errors": rel,
                "worst_rel_error": float(max(rel)),
            }
        )
    return out


def hankel_series(k: float, a: float, r: float, angles: np.ndarray, n_terms: int = 60) -> np.ndarray:
    """Exact Hankel series p_s/p0 at (r, angles); full/even expansion.

    ``p_s = p0 * sum_{n=-inf..inf} A_n H_n^(1)(kr) e^{i n theta}`` with
    ``A_n = -i^n J_n'(ka)/H_n'(ka)``.  Using ``A_{-n} = (-1)^n A_n`` and
    ``H_{-n} = (-1)^n H_n`` the full sum collapses to the even form

        p_s = p0 * [A_0 H_0(kr) + 2 * sum_{n>=1} A_n H_n(kr) cos(n theta)],

    which is what the one-sided ``sum_{n=0..N} A_n H_n e^{i n theta}`` in the
    original spec *does not* reproduce (it omits the ``e^{-i n theta}`` terms
    and therefore violates the rigid-cylinder Neumann condition).
    """
    from scipy.special import jv, jvp, yv, yvp

    ka = k * a
    an = np.array([-1j**n * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka)) for n in range(n_terms)])
    hn = np.array([jv(n, k * r) + 1j * yv(n, k * r) for n in range(n_terms)])
    ns = np.arange(1, n_terms)
    return an[0] * hn[0] + 2.0 * np.sum(
        an[1:, None] * hn[1:, None] * np.cos(ns[:, None] * angles[None, :]),
        axis=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.1, help="cylinder radius [m]")
    parser.add_argument("--ka", type=float, default=1.0, help="dimensionless wavenumber ka")
    parser.add_argument("--panels", type=int, default=1024, help="finest mesh panel count")
    parser.add_argument("--panel-nodes", type=int, default=12, help="Gauss nodes per panel")
    parser.add_argument("--json", default=str(HERE / "results.json"))
    args = parser.parse_args()

    a = args.a
    k = args.ka / a
    ladder_panels = sorted({128, 256, 512, args.panels})

    case = json.loads((HERE / "case.json").read_text())
    ref_values = {
        "theta_0": case["ref"][0]["value"],
        "theta_pi_over_2": case["ref"][1]["value"],
        "theta_pi": case["ref"][2]["value"],
    }

    t_start = time.perf_counter()
    ladder = [solve_level(n, a, k, args.panel_nodes) for n in ladder_panels]
    for row in ladder:
        row["rel_errors"] = [
            float(abs(g - r) / abs(r))
            for g, r in zip(row["abs_ps_far"], ref_values.values())
        ]
        row["worst_rel_error"] = float(max(row["rel_errors"]))
    wall = time.perf_counter() - t_start

    finest = ladder[-1]
    # Convergence order from the last three ladder levels (h ~ 1/N).
    orders = []
    for i in range(2, len(ladder)):
        e_hi = ladder[i]["worst_rel_error"]
        e_lo = ladder[i - 1]["worst_rel_error"]
        if e_hi > 0.0 and e_lo > 0.0:
            orders.append(
                math.log(e_lo / e_hi)
                / math.log(ladder[i]["panels"] / ladder[i - 1]["panels"])
            )

    scan = angle_scan(ladder_panels[-1], a, k, args.panel_nodes)
    sensitivity = ring_sensitivity(ladder_panels[-1], a, k, args.panel_nodes)

    verdict = "PASS" if finest["worst_rel_error"] <= float(case["tolerance"]["rel_tol"]) else "FAIL"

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
            "incident_angle_rad": 0.0,
            "panel_nodes": args.panel_nodes,
            "far_field_r_over_a": 10.0,
        },
        "reference": {
            "abs_ps_theta_0": ref_values["theta_0"],
            "abs_ps_theta_pi_over_2": ref_values["theta_pi_over_2"],
            "abs_ps_theta_pi": ref_values["theta_pi"],
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "tolerance": case["tolerance"],
        "ladder": ladder,
        "convergence_order_last3": orders,
        "angle_scan_finest": scan,
        "angle_scan_worst_rel_error": float(max(row["rel_error"] for row in scan)),
        "ring_sensitivity_finest": sensitivity,
    }
    out = Path(args.json)
    out.write_text(json.dumps(results, indent=2, default=_json_default) + "\n")
    print(json.dumps(
        {
            "verdict": verdict,
            "worst_rel_error_finest": finest["worst_rel_error"],
            "rel_tol": float(case["tolerance"]["rel_tol"]),
            "wall_seconds": wall,
            "results": str(out),
        },
        indent=2,
        default=_json_default,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
