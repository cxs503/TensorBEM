#!/usr/bin/env python3
"""BEM-SPHERE-SHELL-ELEC: concentric conducting spherical shell benchmark.

3-D Laplace Dirichlet BEM on a doubly-connected domain -- the vacuum gap
between an inner conducting sphere (radius ``a``, held at potential ``V0``)
and a grounded conducting spherical shell (radius ``b``).  The single-layer
boundary integral equation ``S sigma = phi`` is assembled on both icosphere
surfaces (the gap's outward normal is ``+r`` on the inner surface and ``-r``
on the outer surface, so the direct BEM collapses to the single-layer
representation ``phi(x) = int_Gamma G(x,y) sigma(y) dS``).  The mid-gap
potential, the shell capacitance and the inner-surface field are graded
against the exact radial solution

    V(r)   = V0 * a * (b/r - 1) / (b - a)
    C      = 4*pi*eps0 * a * b / (b - a)
    E_r(a) = V0 * a * b / (a^2 * (b - a))

Reference: Griffiths, Introduction to Electrodynamics, 4th ed., Ch. 3.

The script is self-contained -- it resolves the repo's ``src`` from its own
location, so it runs from any checkout:

    python benchmarks/BEM-SPHERE-SHELL-ELEC/run.py --a 1.0 --b 2.0 --V0 1.0 \
        --panels 2048 --json results.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Resolve the TensorBEM source tree from this script's location:
#   benchmarks/BEM-SPHERE-SHELL-ELEC/run.py -> repo root -> src/
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorbem.geometry3d import icosphere  # noqa: E402
from tensorbem.kernels3d import (  # noqa: E402
    duffy_quadrature_batch,
    fundamental_solution_3d,
)
from tensorbem.solver3d import assemble_surface_matrices  # noqa: E402
from tensorbem.spherical_panels3d import (  # noqa: E402
    assemble_single_layer_spherical,
    spherical_panel_centroids,
    spherical_panel_quadrature,
)

EPS0 = 8.8541878128e-12
FOUR_PI = 4.0 * math.pi


# ---------------------------------------------------------------------------
# Reference (textbook closed form, independent of the BEM solve)
# ---------------------------------------------------------------------------
def exact_potential(r: float, a: float, b: float, V0: float) -> float:
    """Exact radial potential ``V(r) = V0*a*(b/r - 1)/(b - a)`` in the gap."""
    return V0 * a * (b / r - 1.0) / (b - a)


def exact_capacitance(a: float, b: float) -> float:
    """Exact shell capacitance ``C = 4*pi*eps0*a*b/(b - a)`` (farad)."""
    return FOUR_PI * EPS0 * a * b / (b - a)


def exact_field_inner(a: float, b: float, V0: float) -> float:
    """Exact radial field at the inner surface ``E_r(a) = V0*a*b/(a^2*(b-a))``."""
    return V0 * a * b / (a * a * (b - a))


# ---------------------------------------------------------------------------
# BEM assembly (single-layer representation on the two-surface gap)
# ---------------------------------------------------------------------------
def icosphere_subdivision_for_panels(target: int) -> int:
    """Nearest icosphere subdivision for a target per-surface panel count.

    The icosphere panel count is ``20 * 4**subdivision``; the subdivision whose
    count is closest to ``target`` is returned (e.g. 2048 -> 3, i.e. 1280
    panels per surface).
    """
    best = 0
    best_n = 20
    for sub in range(0, 8):
        n = 20 * 4 ** sub
        if abs(n - target) < abs(best_n - target):
            best = sub
            best_n = n
    return best


def assemble_single_layer(
    inner: Any, outer: Any, quadrature_order: int = 8
) -> np.ndarray:
    """Assemble the full single-layer matrix ``S`` for the two-surface gap.

    Block layout (inner surface first, then outer)::

        S = [[S_aa, S_ab],
             [S_ba, S_bb]]

    where ``S_ij[m, n] = int_{panel_n of surface j} G(x_m on surface i, y) dS``.
    The self blocks come from :func:`tensorbem.solver3d.assemble_surface_matrices`
    (exact polar self-term + Duffy off-diagonal); the cross blocks are
    non-singular (the surfaces are separated by ``b - a``) and use the same
    Duffy quadrature on the source panels.
    """
    n_a = inner.panel_count
    n_b = outer.panel_count
    S_aa, _ = assemble_surface_matrices(inner, quadrature_order=quadrature_order)
    S_bb, _ = assemble_surface_matrices(outer, quadrature_order=quadrature_order)

    va0, va1, va2 = (
        inner.vertices[inner.faces[:, 0]],
        inner.vertices[inner.faces[:, 1]],
        inner.vertices[inner.faces[:, 2]],
    )
    vb0, vb1, vb2 = (
        outer.vertices[outer.faces[:, 0]],
        outer.vertices[outer.faces[:, 1]],
        outer.vertices[outer.faces[:, 2]],
    )
    qpa, wa = duffy_quadrature_batch(va0, va1, va2, order=quadrature_order)
    qpb, wb = duffy_quadrature_batch(vb0, vb1, vb2, order=quadrature_order)
    ca = inner.centroids
    cb = outer.centroids

    # S_ab[i, j] = sum_q G(ca_i, qpb[j, q]) * wb[j, q]
    S_ab = np.empty((n_a, n_b), dtype=float)
    for i in range(n_a):
        r = np.linalg.norm(ca[i][None, None, :] - qpb, axis=2)
        S_ab[i] = np.sum(fundamental_solution_3d(r) * wb, axis=1)
    # S_ba[i, j] = sum_q G(cb_i, qpa[j, q]) * wa[j, q]
    S_ba = np.empty((n_b, n_a), dtype=float)
    for i in range(n_b):
        r = np.linalg.norm(cb[i][None, None, :] - qpa, axis=2)
        S_ba[i] = np.sum(fundamental_solution_3d(r) * wa, axis=1)

    return np.block([[S_aa, S_ab], [S_ba, S_bb]])


def solve_gap_single_layer(
    inner: Any, outer: Any, V0: float, quadrature_order: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``S sigma = phi`` for the single-layer density on both surfaces.

    ``phi`` is ``V0`` on every inner panel and ``0`` on every outer panel
    (Dirichlet data).  Returns ``(S, sigma, phi)``.
    """
    S = assemble_single_layer(inner, outer, quadrature_order=quadrature_order)
    n_a = inner.panel_count
    n_b = outer.panel_count
    phi = np.concatenate([np.full(n_a, V0, dtype=float), np.zeros(n_b, dtype=float)])
    sigma = np.linalg.solve(S, phi)
    return S, sigma, phi


def evaluate_gap_potential(
    inner: Any,
    outer: Any,
    sigma: np.ndarray,
    points: np.ndarray,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Evaluate the single-layer potential ``phi(x) = int_Gamma G sigma dS``.

    ``points`` must lie in the gap (``a < |x| < b``); the integrand is smooth
    there and the same Duffy quadrature is used on both source surfaces.
    """
    n_a = inner.panel_count
    sigma_a = sigma[:n_a]
    sigma_b = sigma[n_a:]

    va0, va1, va2 = (
        inner.vertices[inner.faces[:, 0]],
        inner.vertices[inner.faces[:, 1]],
        inner.vertices[inner.faces[:, 2]],
    )
    vb0, vb1, vb2 = (
        outer.vertices[outer.faces[:, 0]],
        outer.vertices[outer.faces[:, 1]],
        outer.vertices[outer.faces[:, 2]],
    )
    qpa, wa = duffy_quadrature_batch(va0, va1, va2, order=quadrature_order)
    qpb, wb = duffy_quadrature_batch(vb0, vb1, vb2, order=quadrature_order)

    points = np.asarray(points, dtype=float)
    out = np.zeros(len(points), dtype=float)
    for m, x in enumerate(points):
        r = np.linalg.norm(x[None, None, :] - qpa, axis=2)
        out[m] += np.sum(fundamental_solution_3d(r) * sigma_a[:, None] * wa)
        r = np.linalg.norm(x[None, None, :] - qpb, axis=2)
        out[m] += np.sum(fundamental_solution_3d(r) * sigma_b[:, None] * wb)
    return out


def assemble_single_layer_spherical_gap(
    inner: Any,
    outer: Any,
    radius_a: float,
    radius_b: float,
    quadrature_order: int = 8,
    self_order: int = 64,
    rho_order: int = 16,
) -> np.ndarray:
    """Assemble the single-layer matrix ``S`` on exact spherical panels.

    Same block layout as :func:`assemble_single_layer`, but every quadrature
    point lies on the sphere: the flat icosphere panels are radially
    projected with the exact area Jacobian (see
    :mod:`tensorbem.spherical_panels3d`).  The self blocks come from
    :func:`tensorbem.spherical_panels3d.assemble_single_layer_spherical`
    (projected Duffy off-diagonal + polar-sector self integral); the cross
    blocks are non-singular and use the projected Duffy rule.
    """
    n_a = inner.panel_count
    n_b = outer.panel_count
    S_aa = assemble_single_layer_spherical(
        inner, radius_a, quadrature_order=quadrature_order,
        self_order=self_order, rho_order=rho_order,
    )
    S_bb = assemble_single_layer_spherical(
        outer, radius_b, quadrature_order=quadrature_order,
        self_order=self_order, rho_order=rho_order,
    )

    fa = inner.vertices[inner.faces]
    fb = outer.vertices[outer.faces]
    ca = spherical_panel_centroids(fa[:, 0], fa[:, 1], fa[:, 2], radius_a)
    cb = spherical_panel_centroids(fb[:, 0], fb[:, 1], fb[:, 2], radius_b)
    qa, wa = spherical_panel_quadrature(
        fa[:, 0], fa[:, 1], fa[:, 2], radius_a, order=quadrature_order
    )
    qb, wb = spherical_panel_quadrature(
        fb[:, 0], fb[:, 1], fb[:, 2], radius_b, order=quadrature_order
    )

    S_ab = np.empty((n_a, n_b), dtype=float)
    for i in range(n_a):
        r = np.linalg.norm(ca[i][None, None, :] - qb, axis=2)
        S_ab[i] = np.sum(fundamental_solution_3d(r) * wb, axis=1)
    S_ba = np.empty((n_b, n_a), dtype=float)
    for i in range(n_b):
        r = np.linalg.norm(cb[i][None, None, :] - qa, axis=2)
        S_ba[i] = np.sum(fundamental_solution_3d(r) * wa, axis=1)

    return np.block([[S_aa, S_ab], [S_ba, S_bb]])


def solve_gap_single_layer_spherical(
    inner: Any,
    outer: Any,
    radius_a: float,
    radius_b: float,
    V0: float,
    quadrature_order: int = 8,
    self_order: int = 64,
    rho_order: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``S sigma = phi`` on spherical panels (Dirichlet data ``V0``/0)."""
    S = assemble_single_layer_spherical_gap(
        inner, outer, radius_a, radius_b,
        quadrature_order=quadrature_order, self_order=self_order, rho_order=rho_order,
    )
    n_a = inner.panel_count
    n_b = outer.panel_count
    phi = np.concatenate([np.full(n_a, V0, dtype=float), np.zeros(n_b, dtype=float)])
    sigma = np.linalg.solve(S, phi)
    return S, sigma, phi


def evaluate_gap_potential_spherical(
    inner: Any,
    outer: Any,
    sigma: np.ndarray,
    points: np.ndarray,
    radius_a: float,
    radius_b: float,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Single-layer potential at gap points, sources on spherical panels."""
    n_a = inner.panel_count
    sigma_a = sigma[:n_a]
    sigma_b = sigma[n_a:]

    fa = inner.vertices[inner.faces]
    fb = outer.vertices[outer.faces]
    qa, wa = spherical_panel_quadrature(
        fa[:, 0], fa[:, 1], fa[:, 2], radius_a, order=quadrature_order
    )
    qb, wb = spherical_panel_quadrature(
        fb[:, 0], fb[:, 1], fb[:, 2], radius_b, order=quadrature_order
    )

    points = np.asarray(points, dtype=float)
    out = np.zeros(len(points), dtype=float)
    for m, x in enumerate(points):
        r = np.linalg.norm(x[None, None, :] - qa, axis=2)
        out[m] += np.sum(fundamental_solution_3d(r) * sigma_a[:, None] * wa)
        r = np.linalg.norm(x[None, None, :] - qb, axis=2)
        out[m] += np.sum(fundamental_solution_3d(r) * sigma_b[:, None] * wb)
    return out


def _fast_condition_estimate(S: np.ndarray) -> float:
    """Cheap 1-norm condition estimate (avoids the O(n^3) SVD for large n)."""
    return float(np.linalg.cond(S, p=1))


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------
def run_case(
    a: float,
    b: float,
    V0: float,
    panels: int,
    quadrature_order: int = 8,
    mid_gap_fraction: float = 0.5,
    panel_geometry: str = "spherical",
) -> dict[str, Any]:
    """Run the benchmark for one mesh and return the full result record.

    ``panels`` is the target per-surface panel count; it is mapped to the
    nearest icosphere subdivision.  ``mid_gap_fraction`` places the mid-gap
    probe at ``r = a + (b - a)*fraction`` (default 0.5 -> r = 1.5).
    ``panel_geometry`` selects the panel discretization: ``"spherical"``
    (default, m30402) assembles the single-layer operator on exact curved
    spherical panels via radial projection; ``"flat"`` keeps the legacy
    flat-triangle panels (retained for the faceting-error comparison).
    """
    if panel_geometry not in ("spherical", "flat"):
        raise ValueError("panel_geometry must be 'spherical' or 'flat'")
    sub = icosphere_subdivision_for_panels(panels)
    inner = icosphere(sub, radius=a)
    outer = icosphere(sub, radius=b)
    n_a = inner.panel_count
    n_b = outer.panel_count

    t0 = time.time()
    if panel_geometry == "spherical":
        S, sigma, phi = solve_gap_single_layer_spherical(inner, outer, a, b, V0, quadrature_order)
    else:
        S, sigma, phi = solve_gap_single_layer(inner, outer, V0, quadrature_order)
    t_assemble = time.time() - t0

    sigma_a = sigma[:n_a]
    sigma_b = sigma[n_a:]

    # Mid-gap potential probe
    r_mid = a + (b - a) * mid_gap_fraction
    probe = np.array([[0.0, 0.0, r_mid]])
    if panel_geometry == "spherical":
        V_mid = float(
            evaluate_gap_potential_spherical(inner, outer, sigma, probe, a, b, quadrature_order)[0]
        )
        # Spherical panel areas from the projected weights (exact for
        # constants); the flat mesh areas would undercount the sphere area.
        fa = inner.vertices[inner.faces]
        _, wa = spherical_panel_quadrature(
            fa[:, 0], fa[:, 1], fa[:, 2], a, order=quadrature_order
        )
        areas_a = wa.sum(axis=1)
    else:
        V_mid = float(evaluate_gap_potential(inner, outer, sigma, probe)[0])
        areas_a = inner.areas

    # Shell capacitance: Q_inner = eps0 * int_{Gamma_a} sigma_a dS (sigma = -dphi/dn
    # on the inner conductor, whose outward normal points into the gap), C = Q/V0.
    Q_inner = EPS0 * float(np.sum(sigma_a * areas_a))
    C = Q_inner / V0

    # Inner-surface field: E_r(a) = -dphi/dr|_a = sigma_a (mean over inner panels).
    E_r_a = float(np.mean(sigma_a))

    # Reference values (textbook closed form)
    V_ref = exact_potential(r_mid, a, b, V0)
    C_ref = exact_capacitance(a, b)
    E_ref = exact_field_inner(a, b, V0)

    rel = {
        "V_mid": abs(V_mid - V_ref) / abs(V_ref),
        "C": abs(C - C_ref) / abs(C_ref),
        "E_r_a": abs(E_r_a - E_ref) / abs(E_ref),
    }

    return {
        "subdivision": int(sub),
        "panels_per_surface": {"inner": int(n_a), "outer": int(n_b)},
        "total_panels": int(n_a + n_b),
        "a_m": float(a),
        "b_m": float(b),
        "V0_V": float(V0),
        "r_mid_m": float(r_mid),
        "quadrature_order": int(quadrature_order),
        "panel_geometry": str(panel_geometry),
        "assemble_time_s": float(t_assemble),
        "sigma_a_mean": float(np.mean(sigma_a)),
        "sigma_a_min": float(np.min(sigma_a)),
        "sigma_a_max": float(np.max(sigma_a)),
        "sigma_b_mean": float(np.mean(sigma_b)),
        "condition_number": (
            _fast_condition_estimate(S) if n_a + n_b <= 4000 else None
        ),
        "got": {
            "V_mid_V": V_mid,
            "C_F": C,
            "E_r_a_V_m": E_r_a,
        },
        "ref": {
            "V_mid_V": V_ref,
            "C_F": C_ref,
            "E_r_a_V_m": E_ref,
        },
        "rel_error": {
            "V_mid": rel["V_mid"],
            "C": rel["C"],
            "E_r_a": rel["E_r_a"],
        },
        "rel_error_percent": {
            "V_mid": rel["V_mid"] * 100.0,
            "C": rel["C"] * 100.0,
            "E_r_a": rel["E_r_a"] * 100.0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BEM-SPHERE-SHELL-ELEC: concentric conducting spherical shell "
        "(3-D Laplace Dirichlet BEM vs textbook closed form)."
    )
    parser.add_argument("--a", type=float, default=1.0, help="inner sphere radius (m)")
    parser.add_argument("--b", type=float, default=2.0, help="outer shell radius (m)")
    parser.add_argument("--V0", type=float, default=1.0, help="inner potential (V)")
    parser.add_argument(
        "--panels",
        type=int,
        default=2048,
        help="target per-surface panel count (mapped to nearest icosphere "
        "subdivision; 2048 -> 1280 panels/surface)",
    )
    parser.add_argument(
        "--subdivisions",
        type=int,
        nargs="*",
        default=None,
        help="explicit icosphere subdivisions for a convergence sweep "
        "(overrides --panels)",
    )
    parser.add_argument("--json", type=str, default="results.json", help="output JSON path")
    parser.add_argument("--quadrature", type=int, default=8, help="Duffy quadrature order")
    parser.add_argument(
        "--panel-geometry",
        choices=("spherical", "flat"),
        default="spherical",
        help="panel discretization: 'spherical' = exact curved panels via "
        "radial projection (default, m30402); 'flat' = legacy flat triangles",
    )
    args = parser.parse_args(argv)

    if args.subdivisions:
        subs = args.subdivisions
    else:
        subs = [icosphere_subdivision_for_panels(args.panels)]

    records = []
    for sub in subs:
        panels = 20 * 4 ** sub
        records.append(run_case(args.a, args.b, args.V0, panels, args.quadrature, panel_geometry=args.panel_geometry))

    # Convergence order between consecutive refinement levels (h ~ 1/sqrt(N)).
    orders: list[float | None] = []
    for coarse, fine in zip(records[:-1], records[1:]):
        r = (fine["total_panels"] / coarse["total_panels"]) ** 0.5
        e_c = coarse["rel_error"]["V_mid"]
        e_f = fine["rel_error"]["V_mid"]
        if e_f > 0.0 and e_c > 0.0 and r > 1.0:
            orders.append(float(math.log(e_c / e_f) / math.log(r)))
        else:
            orders.append(None)

    finest = records[-1]
    rel_tol = 0.01
    passed = all(v < rel_tol for v in finest["rel_error"].values())

    output = {
        "case": "BEM-SPHERE-SHELL-ELEC",
        "params": {
            "a_m": args.a,
            "b_m": args.b,
            "V0_V": args.V0,
            "eps_F_m": EPS0,
            "quadrature_order": args.quadrature,
        },
        "levels": records,
        "observed_order_V_mid": orders,
        "finest": {
            "subdivision": finest["subdivision"],
            "panels_per_surface": finest["panels_per_surface"],
            "got": finest["got"],
            "ref": finest["ref"],
            "rel_error": finest["rel_error"],
            "rel_error_percent": finest["rel_error_percent"],
        },
        "tolerance": {"rel_tol": rel_tol, "passed": bool(passed)},
        "verdict": "PASS" if passed else "FAIL",
    }

    out_path = Path(args.json)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
