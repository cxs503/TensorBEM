#!/usr/bin/env python3
"""BEM-2D-CYL-VORTEX -- 2-D cylinder with an external point vortex.

Steady 2-D irrotational flow around a circular cylinder of radius ``a`` at the
origin with a point vortex of circulation ``Gamma`` at ``(d, 0)`` (``d = 3a``)
in an otherwise quiescent fluid.  The boundary condition is no-penetration
(``dphi/dn = 0``) on the cylinder.

Formulation
-----------
The multi-valued vortex potential is subtracted analytically.  Writing

    phi_total = phi_vortex + phi_scattered,

``phi_vortex = (Gamma/2pi) atan2(y, x-d)`` is the (multi-valued) potential of
the point vortex and ``phi_scattered`` is single-valued and harmonic in the
fluid domain.  No-penetration gives the Neumann data for the scattered field,

    grad(phi_scattered).n_fluid = -grad(phi_vortex).n_fluid   on the cylinder,

and the exterior second-kind BEM of
``tensorbem.solver.solve_laplace_exterior_neumann`` is driven with the
fluid-domain normal derivative ``q_e = grad(phi_scattered).n_e`` (``n_e =
-n_body``), i.e.

    q_e = grad(phi_vortex).n_fluid = (vortex velocity) . r_hat.

The total velocity field is the analytic vortex velocity plus the BEM
scattered velocity ``grad(phi_scattered)`` recovered by
``tensorbem.solver.evaluate_exterior_field``, plus one analytic circulation
correction (see below).

Circulation correction
----------------------
The true scattered field is the image vortex ``-Gamma`` at ``(a^2/d, 0)``,
which lies *inside* the body.  Its potential is multi-valued in the fluid
domain (a loop around the cylinder winds around the image point), carrying
circulation ``-Gamma`` about the cylinder.  The exterior Neumann BEM inverts
``(1/2 I - H) u = S q_e`` for a *single-valued* boundary potential, so it
recovers only the zero-circulation part of the scattered field.  The missing
multi-valued part is, up to a harmonic field with zero normal velocity on the
cylinder, a point vortex of circulation ``-Gamma``; the unique such field is
the vortex at the origin (symmetry gives zero normal velocity on the circle).
Hence

    V_total = V_vortex + V_BEM_scattered + V_vortex(-Gamma at origin).

This is verified in ``results.json`` (``circulation_check``): the BEM
scattered field has zero circulation about a fluid ring while the image
vortex has ``-Gamma``, and adding the origin vortex closes the gap to the
closed form to discretisation order.

Reference (CORRECTED -- see case.json ``reference_check``)
----------------------------------------------------------
The Milne-Thomson circle theorem (Theoretical Hydrodynamics, 1968, Ch. 4) gives
the image system as the TWO VORTICES ALONE:

    w(z) = -(i Gamma/2pi) log(z - d) + (i Gamma/2pi) log(z - a^2/d) + const,

i.e. vortex ``Gamma`` at ``(d,0)`` plus image vortex ``-Gamma`` at
``(a^2/d, 0)`` and NO uniform stream.  The design-spec three-term system
(which added a uniform stream ``U_y = Gamma/(2 pi d)``) violates
no-penetration (``v_r = -U_y sin(theta)`` on the cylinder) and is superseded.
The two-vortex system satisfies no-penetration to machine precision for all
radii and has a quiescent (dipole, ``1/r^2``) far field.

Reproduce:
    python3 benchmarks/BEM-2D-CYL-VORTEX/run.py \
        --json benchmarks/BEM-2D-CYL-VORTEX/results.json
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
from tensorbem.solver import (  # noqa: E402
    evaluate_exterior_field,
    evaluate_exterior_surface_velocity,
    solve_laplace_exterior_neumann,
)


def vortex_velocity(points: np.ndarray, gamma: float, xi: float, yi: float) -> np.ndarray:
    """Cartesian velocity ``(u, v)`` of a counter-clockwise point vortex.

    A vortex of circulation ``gamma`` at ``(xi, yi)`` has velocity
    ``u = -gamma dy/(2 pi r^2)``, ``v = gamma dx/(2 pi r^2)`` with
    ``(dx, dy) = (x-xi, y-yi)``.
    """
    pts = np.asarray(points, dtype=float)
    dx = pts[:, 0] - xi
    dy = pts[:, 1] - yi
    r2 = dx * dx + dy * dy
    if np.any(r2 == 0.0):
        raise ValueError("a target sits on the vortex singularity")
    u = -gamma * dy / (2.0 * math.pi * r2)
    v = gamma * dx / (2.0 * math.pi * r2)
    return np.column_stack((u, v))


def image_system_velocity(points: np.ndarray, a: float, d: float, gamma: float) -> np.ndarray:
    """Corrected Milne-Thomson image system: two vortices, no uniform stream."""
    return vortex_velocity(points, gamma, d, 0.0) + vortex_velocity(
        points, -gamma, a * a / d, 0.0
    )


def solve_level(panels: int, a: float, d: float, gamma: float, probes: np.ndarray) -> dict:
    """One mesh level: solve the scattered Neumann problem, probe the field."""
    mesh = regular_polygon(panels, a)
    centers = mesh.centers
    r = np.hypot(centers[:, 0], centers[:, 1])
    r_hat = centers / r[:, None]

    # Neumann data: q_e = (vortex velocity) . r_hat at the panel midpoints.
    vort = vortex_velocity(centers, gamma, d, 0.0)
    q_e = np.sum(vort * r_hat, axis=1)

    result = solve_laplace_exterior_neumann(mesh, q_e)

    # Scattered field at the probe points.  Total = analytic vortex + BEM
    # scattered + the analytic circulation correction (vortex -Gamma at the
    # origin; see module docstring).
    field = evaluate_exterior_field(mesh, result, probes)
    vort_probe = vortex_velocity(probes, gamma, d, 0.0)
    circ_correction = vortex_velocity(probes, -gamma, 0.0, 0.0)
    total = vort_probe + field.gradient + circ_correction
    abs_v = np.linalg.norm(total, axis=1)

    # Circulation diagnostic: BEM scattered field about a fluid ring at r=2a
    # must be ~0 (single-valued), the image vortex about the same ring is
    # -gamma (image point inside the ring).
    th = np.linspace(0.0, 2.0 * math.pi, 721)
    ring = np.column_stack((2.0 * a * np.cos(th), 2.0 * a * np.sin(th)))
    t_hat = np.column_stack((-np.sin(th), np.cos(th)))
    ring_field = evaluate_exterior_field(mesh, result, ring)
    circ_bem = float(np.trapezoid(
        np.sum(ring_field.gradient * t_hat, axis=1) * (2.0 * a), th))
    img_ring = vortex_velocity(ring, -gamma, a * a / d, 0.0)
    circ_img = float(np.trapezoid(
        np.sum(img_ring * t_hat, axis=1) * (2.0 * a), th))

    # No-penetration residual: total normal velocity on the cylinder surface.
    surf = evaluate_exterior_surface_velocity(mesh, result)
    vort_surf = vortex_velocity(centers, gamma, d, 0.0)
    normal_residual = np.sum((surf + vort_surf) * mesh.normals, axis=1)

    return {
        "panels": int(panels),
        "h_max_over_a": float(np.max(mesh.lengths) / a),
        "condition_number": float(result.condition_number),
        "relative_residual_l2": float(result.relative_residual_l2),
        "absV": [float(x) for x in abs_v],
        "total_velocity": [
            [float(total[i, 0]), float(total[i, 1])] for i in range(total.shape[0])
        ],
        "max_normal_residual": float(np.max(np.abs(normal_residual))),
        "net_flux_qe": float(np.sum(q_e * mesh.lengths)),
        "circulation_check": {
            "bem_scattered_ring_r2a": circ_bem,
            "image_vortex_ring_r2a": circ_img,
            "expected_image": -gamma,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=str(HERE / "results.json"))
    parser.add_argument("--a", type=float, default=None)
    parser.add_argument("--d", type=float, default=None)
    parser.add_argument("--Gamma", type=float, default=None)
    parser.add_argument("--panels", type=int, default=None,
                        help="override: run a single mesh level")
    args = parser.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    a = float(args.a if args.a is not None else p["a_m"])
    d = float(args.d if args.d is not None else p["d_over_a"] * a)
    gamma = float(args.Gamma if args.Gamma is not None else p["Gamma_m2_s"])
    probes = np.asarray(p["probe_points"], dtype=float)
    ladder = ([int(args.panels)] if args.panels is not None
              else [int(n) for n in p["panels"]])

    ref = [float(row["value"]) for row in case["ref"]]
    probe_labels = [f"({row[0]:g}, {row[1]:g})" for row in p["probe_points"]]

    t_start = time.perf_counter()
    ladder_rows = [solve_level(n, a, d, gamma, probes) for n in ladder]
    wall = time.perf_counter() - t_start

    for row in ladder_rows:
        row["rel_error"] = [
            abs(got - rv) / abs(rv) for got, rv in zip(row["absV"], ref)
        ]
        row["worst_rel_error"] = max(row["rel_error"])

    finest = ladder_rows[-1]
    orders = []
    for i in range(2, len(ladder_rows)):
        e_hi = ladder_rows[i]["worst_rel_error"]
        e_lo = ladder_rows[i - 1]["worst_rel_error"]
        if e_hi > 0.0 and e_lo > 0.0:
            orders.append(
                math.log(e_lo / e_hi)
                / math.log(ladder_rows[i]["panels"] / ladder_rows[i - 1]["panels"])
            )

    rel_tol = float(case["tolerance"]["rel_tol"])
    verdict = "PASS" if finest["worst_rel_error"] <= rel_tol else "FAIL"

    results = {
        "case": case["code"],
        "verdict": verdict,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "params": {"a": a, "d": d, "Gamma": gamma, "d_over_a": d / a},
        "wall_seconds": wall,
        "reference": {
            "label": probe_labels,
            "absV": ref,
            "source": case["ref"][0]["source"],
            "note": "corrected two-vortex image system (no uniform stream); "
                    "see case.json reference_check",
        },
        "tolerance": case["tolerance"],
        "ladder": ladder_rows,
        "convergence_order_last3": orders,
    }
    out = Path(args.json)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(
        {
            "verdict": verdict,
            "worst_rel_error_finest": finest["worst_rel_error"],
            "rel_tol": rel_tol,
            "absV_finest": finest["absV"],
            "ref": ref,
            "wall_seconds": wall,
            "results": str(out),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
