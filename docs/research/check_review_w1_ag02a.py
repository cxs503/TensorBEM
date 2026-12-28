#!/usr/bin/env python3
"""Independent cross-check for the translating-cylinder added-mass workload (PR #1454).

This script is a *self-contained* constant-panel 2-D boundary-element solver for
the exterior Neumann added-mass problem of a regular polygon (inscribed in a
circle of radius ``a``).  It does **not** import ``tensorbem.solver``,
``tensorbem.geometry`` or any other reviewed module: the mesh, the single-layer
(S) / double-layer (H) matrices and the added-mass integral are all re-derived
here from first principles (numpy only), so the headline number is an
independent reproduction of the physical claim.

Physics
-------
A circular cylinder of radius ``a`` in an unbounded, inviscid, incompressible
fluid of density ``rho`` translates with unit velocity perpendicular to its
axis.  The added mass per unit span is the closed form ``m_a = rho*pi*a**2``
(Lamb, Hydrodynamics, 6th ed., Sec. 6.10).  On a ``n``-panel *inscribed*
regular polygon the discretised problem is the exterior Neumann BEM

    (1/2 I - H) phi = S (-n_x)          (x-translation mode)
    A_xx = -rho * sum_j (n_x_j * L_j) * phi_j

with the analytic panel integrals

    S_ij = (1/2pi) int_0^L ln(1/|x_i - (a_j + s t_j)|) ds
    H_ij = (1/2pi) int_0^L (n_j . (x_i - (a_j + s t_j))) / |...|^2 ds

(the double layer on the collocation panel is zero by the straight-panel
principal value; the single-layer self term is L(1 + ln 2 - ln L)/(2pi)).

The script also evaluates the *exact* added mass of the inscribed polygon from
its Schwarz-Christoffel conformal radius ``c = a/(1 - J)``,
``J = int_1^inf [(1 - t**-n)**(2/n) - 1] dt`` (computed by Gauss-Legendre
quadrature on ``t = 1 + s**n``), as an independent discrete-geometry reference,
and fits the log-log error order of the 32/64/128/256 convergence ladder.

Usage::

    python3 docs/research/check_review_w1_ag02a.py

Output: a JSON document on stdout (or ``--output <path>``) with the
independent 64-panel value, the relative error vs ``rho*pi*a**2``, the
convergence table, the fitted error order and the verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RADIUS = 1.0
DENSITY = 1025.0
CLOSED_FORM = DENSITY * math.pi * RADIUS**2  # 3220.132469929538 kg/m


def regular_polygon_vertices(panels: int, radius: float) -> np.ndarray:
    """CCW vertices of the regular ``panels``-gon inscribed in the circle."""
    if panels < 3:
        raise ValueError("panels must be >= 3")
    angles = 2.0 * math.pi * np.arange(panels) / panels
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


def _log_primitive(z: float, v: float) -> float:
    """Primitive of log(sqrt(z^2 + v^2)):  z(ln r - 1) + v*atan2(z, v)."""
    r = math.hypot(z, v)
    if r == 0.0:
        return 0.0
    return z * (math.log(r) - 1.0) + v * math.atan2(z, v)


def assemble_single_layer(centers: np.ndarray, starts: np.ndarray,
                          tangents: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """S_ij = (1/2pi) int_0^L ln(1/|x_i - (a_j + s t_j)|) ds, analytic."""
    n = len(centers)
    S = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            d = centers[i] - starts[j]
            u = float(np.dot(d, tangents[j]))
            v = float(np.dot(d, np.array([-tangents[j][1], tangents[j][0]])))
            # int_0^L ln(sqrt((u-s)^2+v^2)) ds = F(u) - F(u-L)
            S[i, j] = (_log_primitive(u - lengths[j], v) - _log_primitive(u, v)) / (2.0 * math.pi)
    return S


def assemble_double_layer(centers: np.ndarray, starts: np.ndarray,
                          tangents: np.ndarray, normals: np.ndarray,
                          lengths: np.ndarray) -> np.ndarray:
    """H_ij = (1/2pi) int_0^L (n_j.(x_i - (a_j+s t_j)))/|...|^2 ds, analytic."""
    n = len(centers)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            d = centers[i] - starts[j]
            u = float(np.dot(d, tangents[j]))
            v = float(np.dot(d, normals[j]))
            if i == j:
                # Straight-panel principal value: the double layer on the
                # collocation panel is zero (the two half-panels cancel).
                H[i, j] = 0.0
            elif abs(v) < 1e-300:
                H[i, j] = 0.0  # collinear target off the panel: angle -> 0
            else:
                H[i, j] = (math.atan(u / v) - math.atan((u - lengths[j]) / v)) / (2.0 * math.pi)
    return H


def solve_added_mass_2d(panels: int, radius: float = RADIUS,
                        density: float = DENSITY) -> dict:
    """Independent constant-panel BEM for the x-translation added mass."""
    vertices = regular_polygon_vertices(panels, radius)
    starts = vertices
    ends = np.roll(vertices, -1, axis=0)
    vectors = ends - starts
    lengths = np.hypot(vectors[:, 0], vectors[:, 1])
    tangents = vectors / lengths[:, None]
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))  # outward (CCW)
    centers = starts + 0.5 * vectors

    S = assemble_single_layer(centers, starts, tangents, lengths)
    H = assemble_double_layer(centers, starts, tangents, normals, lengths)
    n = panels
    system = 0.5 * np.eye(n) - H
    rhs = S @ (-normals[:, 0])
    phi = np.linalg.solve(system, rhs)
    # residual check
    rel_res = np.linalg.norm(system @ phi - rhs) / np.linalg.norm(rhs)
    # A_xx = -rho * sum_j (n_x_j L_j) phi_j
    added_mass = -density * float(np.dot(normals[:, 0] * lengths, phi))
    # symmetry: also solve the y mode
    phi_y = np.linalg.solve(system, S @ (-normals[:, 1]))
    added_mass_y = -density * float(np.dot(normals[:, 1] * lengths, phi_y))
    cond = np.linalg.cond(system)
    return {
        "panels": panels,
        "added_mass_per_unit_span": added_mass,
        "added_mass_y": added_mass_y,
        "closed_form": CLOSED_FORM,
        "relative_error": abs(added_mass - CLOSED_FORM) / CLOSED_FORM,
        "x_minus_y_relative": abs(added_mass - added_mass_y) / abs(added_mass),
        "max_relative_residual_l2": rel_res,
        "condition_number": cond,
        "polygon_area": float(0.5 * np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1)
                                           - np.roll(vertices[:, 0], -1) * vertices[:, 1])),
        "area_ratio": float(0.5 * np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1)
                                         - np.roll(vertices[:, 0], -1) * vertices[:, 1])) / (math.pi * radius**2),
    }


def conformal_radius_polygon(panels: int, radius: float = RADIUS) -> float:
    """Exact conformal radius of the inscribed n-gon: c = a/(1 - J).

    J = int_1^inf [(1 - t**-n)**(2/n) - 1] dt, evaluated by Gauss-Legendre
    quadrature on t = 1 + s**n (s in [0,1]) plus the analytic tail.
    """
    n = panels
    t_end = 4.0
    s_end = (t_end - 1.0) ** (1.0 / n)
    nodes, weights = np.polynomial.legendre.leggauss(256)
    s = 0.5 * s_end * (nodes + 1.0)
    w = 0.5 * s_end * weights
    t = 1.0 + s**n
    with np.errstate(divide="ignore"):
        exponent = (2.0 / n) * np.log1p(-(t ** (-n)))
    exponent = np.where(np.isfinite(exponent), exponent, -np.inf)
    integrand = np.expm1(exponent)
    j_quad = float(np.sum(w * integrand * n * s ** (n - 1)))
    j_tail = -(2.0 / n) / (n - 1.0) * t_end ** (-(n - 1))
    return radius / (1.0 - (j_quad + j_tail))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    panels_ladder = (32, 64, 128, 256)
    convergence = []
    for p in panels_ladder:
        row = solve_added_mass_2d(p)
        c = conformal_radius_polygon(p)
        poly_ref = DENSITY * math.pi * c**2
        convergence.append({
            "panels": p,
            "added_mass_per_unit_span": row["added_mass_per_unit_span"],
            "relative_error": row["relative_error"],
            "inscribed_polygon_reference": poly_ref,
            "error_vs_inscribed_polygon": abs(row["added_mass_per_unit_span"] - poly_ref) / poly_ref,
            "condition_number": row["condition_number"],
        })

    # log-log error order from the first three ladder points (32->64->128)
    e0, e1, e2 = (convergence[0]["relative_error"], convergence[1]["relative_error"],
                  convergence[2]["relative_error"])
    order_32_64 = math.log(e0 / e1) / math.log(2.0)
    order_64_128 = math.log(e1 / e2) / math.log(2.0)

    primary = solve_added_mass_2d(64)
    doc = {
        "independent_solver": "self-contained constant-panel 2-D BEM (numpy only), "
                              "no import of tensorbem.solver/geometry",
        "closed_form_rho_pi_a2": CLOSED_FORM,
        "primary_64": primary,
        "convergence": convergence,
        "observed_error_order_32_64": order_32_64,
        "observed_error_order_64_128": order_64_128,
        "verdict_64": "PASS" if primary["relative_error"] <= 0.01 else "FAIL",
    }
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
