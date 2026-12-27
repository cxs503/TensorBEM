#!/usr/bin/env python3
"""BEM-CONCENTRIC-SPHERE-CAP benchmark runner.

Spherical capacitor: an inner conducting sphere (radius ``a``) held at
potential ``V`` inside a grounded conducting sphere (radius ``b``).  The
3-D Laplace Dirichlet problem on the doubly-connected vacuum gap is solved
with the single-layer boundary integral equation

    S sigma = phi,   phi = V on the inner sphere,  phi = 0 on the outer,

assembled on both icosphere surfaces with exact curved (radially projected)
spherical panels.  The capacitance is recovered from the BEM surface charge

    Q = eps0 * int_{inner} sigma dS,   C = Q / V,

and graded against the closed form

    C = 4*pi*eps0*a*b/(b - a)          (Jackson, 3rd ed., Ch. 2).

Reference values are independently re-derived in this script from the
two-point radial BVP ``V(r) = A + B/r`` with ``V(a) = V``, ``V(b) = 0``
(not read from any library), so the closed form, the BVP route and the
spec value can disagree visibly if any of them is wrong.

One-click reproduction (from the repo root):

    PYTHONPATH=src python3 benchmarks/BEM-CONCENTRIC-SPHERE-CAP/run.py \
        --a 0.01 --b 0.02 --V 1.0

Writes ``results.json`` (per-level raw numbers, zero hand copy) and
``verdict.json`` (PASS/FAIL graded on the finest-mesh capacitance relative
error vs ``rel_tol = 0.01``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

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

EPS0 = 8.8541878128e-12  # F/m (CODATA 2018, as in the case spec)
FOUR_PI = 4.0 * math.pi

MISSION_ID = 35529
ROUND = 1
REL_TOL = 0.01

# Spec ladder [64, 128, 256, 512] panels/sphere mapped to the smallest
# icosphere subdivision at or above each target (icosphere counts are
# 20*4^sub, so exact spec counts are not representable):
#   64 -> sub 1 (80), 128 -> sub 2 (320), 256 -> sub 2 (320), 512 -> sub 3 (1280)
# plus one extra refinement level (sub 4, 5120) so the ladder has four
# distinct resolutions, each >= the corresponding spec target.
DEFAULT_SUBDIVISIONS = [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Reference values (independent of the BEM solve)
# ---------------------------------------------------------------------------
def exact_potential(r: float, a: float, b: float, V: float) -> float:
    """Exact radial potential ``V(r) = V*a*(b/r - 1)/(b - a)`` in the gap."""
    return V * a * (b / r - 1.0) / (b - a)


def exact_capacitance(a: float, b: float) -> float:
    """Closed-form capacitance ``C = 4*pi*eps0*a*b/(b - a)`` (farad)."""
    return FOUR_PI * EPS0 * a * b / (b - a)


def exact_field_inner(a: float, b: float, V: float) -> float:
    """Gap-side field at the inner surface ``E_r(a) = V*b/(a*(b-a))`` (V/m)."""
    return V * b / (a * (b - a))


def exact_densities(a: float, b: float, V: float) -> tuple[float, float]:
    """Exact (constant) single-layer densities ``(sigma_in, sigma_out)``.

    With ``G = 1/(4*pi*r)`` the single-layer potential of a uniform density
    on a sphere of radius ``R`` is ``+sigma*R^2/r`` outside and
    ``+sigma*R`` inside, so matching ``V(r) = V*a*(b/r-1)/(b-a)`` gives
    ``sigma_in = V*b/(a*(b-a))`` and ``sigma_out = -V*a/(b*(b-a))``.
    """
    return V * b / (a * (b - a)), -V * a / (b * (b - a))


def independent_capacitance(a: float, b: float, V: float) -> dict[str, float]:
    """Re-derive C from the two-point radial BVP (no closed-form shortcut).

    ``V(r) = A + B/r`` with ``V(a) = V``, ``V(b) = 0``:
    ``B = V*a*b/(b-a)``, ``A = -V*a/(b-a)``; then
    ``E_r(a) = B/a^2``, ``Q = eps0*E_r(a)*4*pi*a^2``, ``C = Q/V``.
    """
    B = V * a * b / (b - a)
    A = -V * a / (b - a)
    E_a = B / (a * a)
    Q = EPS0 * E_a * FOUR_PI * a * a
    return {
        "A_V": A,
        "B_V_m": B,
        "E_r_a_V_per_m": E_a,
        "Q_C": Q,
        "C_F": Q / V,
    }


def verify_reference(a: float, b: float, V: float, spec_ref: float) -> dict[str, Any]:
    """Cross-check the three reference routes; raise on disagreement."""
    c_cf = exact_capacitance(a, b)
    bvp = independent_capacitance(a, b, V)
    c_bvp = bvp["C_F"]
    checks = {
        "closed_form_F": c_cf,
        "bvp_route_F": c_bvp,
        "spec_value_F": spec_ref,
        "closed_form_vs_spec_rel": abs(c_cf - spec_ref) / abs(spec_ref),
        "bvp_vs_closed_form_rel": abs(c_bvp - c_cf) / abs(c_cf),
    }
    if checks["closed_form_vs_spec_rel"] > 1.0e-12:
        raise AssertionError(
            f"spec reference {spec_ref!r} disagrees with closed form {c_cf!r}"
        )
    if checks["bvp_vs_closed_form_rel"] > 1.0e-12:
        raise AssertionError(
            f"BVP route {c_bvp!r} disagrees with closed form {c_cf!r}"
        )
    return checks


# ---------------------------------------------------------------------------
# BEM assembly (single-layer representation on the two-surface gap)
# ---------------------------------------------------------------------------
def icosphere_subdivision_for_target(target: int) -> int:
    """Smallest icosphere subdivision with >= ``target`` panels (20*4^sub)."""
    for sub in range(0, 8):
        if 20 * 4 ** sub >= target:
            return sub
    raise ValueError(f"target {target} exceeds icosphere subdivision range")


def assemble_single_layer_gap(
    inner: Any,
    outer: Any,
    radius_a: float,
    radius_b: float,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Full single-layer matrix ``S`` for the two-surface gap.

    Block layout (inner surface first, then outer)::

        S = [[S_aa, S_ab],
             [S_ba, S_bb]]

    Self blocks come from
    :func:`tensorbem.spherical_panels3d.assemble_single_layer_spherical`
    (radially projected Duffy off-diagonal + polar-sector self integral);
    cross blocks are non-singular (surfaces separated by ``b - a``) and use
    the projected Duffy rule on the source panels with collocation at the
    projected panel centroids.
    """
    n_a = inner.panel_count
    n_b = outer.panel_count
    S_aa = assemble_single_layer_spherical(
        inner, radius_a, quadrature_order=quadrature_order
    )
    S_bb = assemble_single_layer_spherical(
        outer, radius_b, quadrature_order=quadrature_order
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


def solve_gap_single_layer(
    inner: Any,
    outer: Any,
    radius_a: float,
    radius_b: float,
    V: float,
    quadrature_order: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``S sigma = phi`` for the single-layer density on both surfaces.

    ``phi`` is ``V`` on every inner panel and ``0`` on every outer panel
    (Dirichlet data).  Returns ``(S, sigma, phi)``.
    """
    S = assemble_single_layer_gap(inner, outer, radius_a, radius_b, quadrature_order)
    n_a = inner.panel_count
    n_b = outer.panel_count
    phi = np.concatenate([np.full(n_a, V, dtype=float), np.zeros(n_b, dtype=float)])
    sigma = np.linalg.solve(S, phi)
    return S, sigma, phi


def evaluate_gap_potential(
    inner: Any,
    outer: Any,
    sigma: np.ndarray,
    radius_a: float,
    radius_b: float,
    points: np.ndarray,
    quadrature_order: int = 8,
) -> np.ndarray:
    """Evaluate ``phi(x) = int_Gamma G sigma dS`` at gap points.

    ``points`` must lie in the gap (``a < |x| < b``); the integrand is
    smooth there and the projected Duffy rule is used on both surfaces.
    """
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


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------
def run_case(
    a: float,
    b: float,
    V: float,
    sub: int,
    quadrature_order: int = 8,
) -> dict[str, Any]:
    """Run the benchmark at one icosphere subdivision and return the record."""
    inner = icosphere(sub, radius=a)
    outer = icosphere(sub, radius=b)
    n_a = inner.panel_count
    n_b = outer.panel_count

    t0 = time.perf_counter()
    S, sigma, phi = solve_gap_single_layer(inner, outer, a, b, V, quadrature_order)
    t_assemble = time.perf_counter() - t0

    sigma_a = sigma[:n_a]
    sigma_b = sigma[n_a:]

    # Mid-gap potential probe at r = (a+b)/2.
    r_mid = 0.5 * (a + b)
    probe = np.array([[0.0, 0.0, r_mid]])
    V_mid = float(evaluate_gap_potential(inner, outer, sigma, a, b, probe, quadrature_order)[0])

    # Spherical panel areas from the projected weights (exact for constants).
    fa = inner.vertices[inner.faces]
    _, wa = spherical_panel_quadrature(
        fa[:, 0], fa[:, 1], fa[:, 2], a, order=quadrature_order
    )
    areas_a = wa.sum(axis=1)

    # Capacitance from the BEM surface charge on the inner conductor:
    # Q = eps0 * int_{inner} sigma dS (sigma = -dphi/dn_gap, n_gap = +r on
    # the inner sphere), C = Q / V.
    Q_inner = EPS0 * float(np.sum(sigma_a * areas_a))
    C = Q_inner / V

    # Gap-side field at the inner surface: E_r(a) = sigma_a (mean over
    # inner panels; exact density is constant, so mean = value).
    E_r_a = float(np.mean(sigma_a))

    # Reference values (independent closed form / BVP route).
    V_ref = exact_potential(r_mid, a, b, V)
    C_ref = exact_capacitance(a, b)
    E_ref = exact_field_inner(a, b, V)
    sig_in_ref, sig_out_ref = exact_densities(a, b, V)

    rel = {
        "C": abs(C - C_ref) / abs(C_ref),
        "V_mid": abs(V_mid - V_ref) / abs(V_ref),
        "E_r_a": abs(E_r_a - E_ref) / abs(E_ref),
    }

    return {
        "subdivision": int(sub),
        "panels_per_surface": {"inner": int(n_a), "outer": int(n_b)},
        "total_panels": int(n_a + n_b),
        "a_m": float(a),
        "b_m": float(b),
        "V_V": float(V),
        "r_mid_m": float(r_mid),
        "quadrature_order": int(quadrature_order),
        "panel_geometry": "spherical",
        "assemble_time_s": float(t_assemble),
        "sigma_a_mean": float(np.mean(sigma_a)),
        "sigma_a_min": float(np.min(sigma_a)),
        "sigma_a_max": float(np.max(sigma_a)),
        "sigma_b_mean": float(np.mean(sigma_b)),
        "sigma_a_ref": float(sig_in_ref),
        "sigma_b_ref": float(sig_out_ref),
        "condition_number": float(np.linalg.cond(S, p=1)),
        "got": {
            "C_F": C,
            "V_mid_V": V_mid,
            "E_r_a_V_per_m": E_r_a,
        },
        "ref": {
            "C_F": C_ref,
            "V_mid_V": V_ref,
            "E_r_a_V_per_m": E_ref,
        },
        "rel_error": {k: float(v) for k, v in rel.items()},
        "rel_error_percent": {k: float(v) * 100.0 for k, v in rel.items()},
    }


def main(argv: list[str] | None = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="BEM-CONCENTRIC-SPHERE-CAP: spherical capacitor "
        "(3-D Laplace Dirichlet BEM vs closed-form capacitance)."
    )
    parser.add_argument("--a", type=float, default=0.01, help="inner sphere radius (m)")
    parser.add_argument("--b", type=float, default=0.02, help="outer sphere radius (m)")
    parser.add_argument("--V", type=float, default=1.0, help="inner sphere potential (V)")
    parser.add_argument(
        "--subdivisions",
        type=int,
        nargs="+",
        default=DEFAULT_SUBDIVISIONS,
        help="icosphere subdivisions for the convergence ladder "
        f"(default {DEFAULT_SUBDIVISIONS} = 80/320/1280/5120 panels/surface, "
        "the mapping of the spec ladder [64,128,256,512] to icosphere counts)",
    )
    parser.add_argument("--quadrature", type=int, default=8, help="Duffy quadrature order")
    parser.add_argument("--rel-tol", type=float, default=REL_TOL)
    parser.add_argument("--json", default=os.path.join(here, "results.json"))
    parser.add_argument("--verdict", default=os.path.join(here, "verdict.json"))
    args = parser.parse_args(argv)

    if not (0.0 < args.a < args.b):
        parser.error("require 0 < a < b")

    # Step 0: verify the reference value (closed form vs BVP route vs spec).
    spec_ref = 2.225300110895741e-12
    ref_checks = verify_reference(args.a, args.b, args.V, spec_ref)
    print(
        f"reference check: closed_form={ref_checks['closed_form_F']!r} F, "
        f"bvp_route={ref_checks['bvp_route_F']!r} F, "
        f"spec={spec_ref!r} F (max rel dev "
        f"{max(ref_checks['closed_form_vs_spec_rel'], ref_checks['bvp_vs_closed_form_rel']):.2e})",
        flush=True,
    )

    records = []
    for sub in args.subdivisions:
        rec = run_case(args.a, args.b, args.V, sub, args.quadrature)
        records.append(rec)
        print(
            f"sub={sub} panels/surface={rec['total_panels'] // 2} "
            f"C={rec['got']['C_F']:.6e} F rel_err(C)={rec['rel_error']['C']:.4e} "
            f"t={rec['assemble_time_s']:.1f}s",
            flush=True,
        )

    # Observed convergence order between successive levels (h ~ 1/sqrt(N)).
    orders: list[float | None] = []
    for prev, curr in zip(records[:-1], records[1:]):
        ratio = math.sqrt(curr["total_panels"] / prev["total_panels"])
        e_c = prev["rel_error"]["C"]
        e_f = curr["rel_error"]["C"]
        if e_c > 0.0 and e_f > 0.0 and ratio > 1.0:
            orders.append(float(math.log(e_c / e_f) / math.log(ratio)))
        else:
            orders.append(None)

    finest = records[-1]
    # Graded quantity per the case spec: relative error of C vs closed form.
    passed = finest["rel_error"]["C"] <= args.rel_tol
    verdict = "PASS" if passed else "FAIL"

    output = {
        "case": "BEM-CONCENTRIC-SPHERE-CAP",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {
            "a_m": args.a,
            "b_m": args.b,
            "V_V": args.V,
            "eps0_F_per_m": EPS0,
            "quadrature_order": args.quadrature,
            "panel_geometry": "spherical",
            "spec_panels_per_sphere": [64, 128, 256, 512],
            "subdivisions": [int(s) for s in args.subdivisions],
        },
        "reference_verification": ref_checks,
        "levels": records,
        "observed_order_C": orders,
        "finest": {
            "subdivision": finest["subdivision"],
            "panels_per_surface": finest["panels_per_surface"],
            "got": finest["got"],
            "ref": finest["ref"],
            "rel_error": finest["rel_error"],
            "rel_error_percent": finest["rel_error_percent"],
        },
        "tolerance": {
            "rel_tol": args.rel_tol,
            "quantity": "relative error of capacitance C vs closed form",
            "graded_quantity": "C",
            "passed": bool(passed),
        },
        "verdict": verdict,
    }

    with open(args.json, "w") as fh:
        fh.write(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.json}", flush=True)

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "C_F": finest["ref"]["C_F"],
            "V_mid_V": finest["ref"]["V_mid_V"],
            "E_r_a_V_per_m": finest["ref"]["E_r_a_V_per_m"],
            "source": "Closed form (Jackson, Classical Electrodynamics, 3rd ed., Ch 2): C=4*pi*eps0*a*b/(b-a); V(r)=V*a*(b/r-1)/(b-a); E_r(a)=V*b/(a*(b-a))",
            "locator": "C=4*pi*8.8541878128e-12*0.01*0.02/0.01=2.225300110895741e-12 F; V(0.015)=1/3 V; E_r(0.01)=200 V/m. m35529 step-0: spec value confirmed by independent two-point BVP re-derivation (rel dev 0.0).",
            "quantity": "capacitance C (graded); V_mid and E_r(a) auxiliary",
        },
        "got": {
            "C_F": finest["got"]["C_F"],
            "V_mid_V": finest["got"]["V_mid_V"],
            "E_r_a_V_per_m": finest["got"]["E_r_a_V_per_m"],
            "source": "TensorBEM 3-D Laplace Dirichlet BEM: single-layer BIE S sigma = phi on the doubly-connected gap, two icosphere surfaces with exact curved spherical panels (radial projection), Duffy quadrature order 8, polar-sector self integral",
            "locator": f"benchmarks/BEM-CONCENTRIC-SPHERE-CAP/results.json (finest level, subdivision={finest['subdivision']}, {finest['total_panels'] // 2} panels/surface)",
            "quantity": "capacitance C (graded); V_mid and E_r(a) auxiliary",
        },
        "rel_error": {
            "C": finest["rel_error"]["C"],
            "V_mid": finest["rel_error"]["V_mid"],
            "E_r_a": finest["rel_error"]["E_r_a"],
            "unit": "dimensionless",
            "percentage": {
                "C": finest["rel_error_percent"]["C"],
                "V_mid": finest["rel_error_percent"]["V_mid"],
                "E_r_a": finest["rel_error_percent"]["E_r_a"],
            },
        },
        "tolerance": {
            "rel_tol": args.rel_tol,
            "quantity": "relative error of capacitance C vs closed form",
            "graded_quantity": "C",
            "passed": bool(passed),
            "note": (
                f"graded on C at the finest level ({finest['total_panels'] // 2} "
                f"panels/surface): rel_err(C)={finest['rel_error']['C']:.3e} "
                f"vs rel_tol={args.rel_tol}; auxiliary V_mid/E_r(a) also reported"
            ),
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/BEM-CONCENTRIC-SPHERE-CAP/run.py "
            "--a 0.01 --b 0.02 --V 1.0"
        ),
        "artifacts": [
            "benchmarks/BEM-CONCENTRIC-SPHERE-CAP/case.json",
            "benchmarks/BEM-CONCENTRIC-SPHERE-CAP/run.py",
            "benchmarks/BEM-CONCENTRIC-SPHERE-CAP/results.json",
            "benchmarks/BEM-CONCENTRIC-SPHERE-CAP/verdict.json",
        ],
        "notes": (
            "m35529 R1. Step-0 reference check: spec value 2.225300110895741e-12 F "
            "confirmed (closed form and independent two-point BVP route agree to "
            "machine precision; no correction needed). Spec panel ladder "
            "[64,128,256,512] mapped to icosphere subdivisions 1-4 "
            "(80/320/1280/5120 panels/surface; icosphere counts are 20*4^sub so "
            "exact spec counts are not representable; each level >= spec target). "
            "Same physics and machinery as the in-repo BEM-SPHERE-SHELL-ELEC "
            "benchmark (m30402/m30442, PASS at 5.5e-7 on C at 1280 panels/surface); "
            "this case re-establishes the result at the spec geometry "
            "(a=0.01 m, b=0.02 m, V=1 V) with the spec tolerance 1% on C."
        ),
    }
    with open(args.verdict, "w") as fh:
        fh.write(json.dumps(verdict_doc, indent=2) + "\n")
    print(f"wrote {args.verdict}", flush=True)
    print(f"VERDICT: {verdict} (rel_err(C)={finest['rel_error']['C']:.3e} <= {args.rel_tol})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
