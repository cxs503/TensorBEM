#!/usr/bin/env python3
"""BEM-2D-CYL-DIPOLE -- 2-D conducting cylinder in a uniform electric field.

Exterior Dirichlet BEM for the *perturbation* potential of a circular
conducting cylinder (radius ``a``) held at potential ``phi_a`` in a uniform
field ``E0`` along +x.  The applied field potential ``u_inf = -E0 x`` is
harmonic everywhere and is subtracted analytically, so the BEM solves for the
decaying part

    u' = u - u_inf,   u'|_Gamma = phi_a + E0 x,   u' ~ A_1 cos(theta)/r  (r -> inf)

with the single-layer exterior Dirichlet formulation of
``tensorbem.solver.solve_laplace_exterior_dirichlet``.  The dipole
coefficient ``A_1`` is extracted by a least-squares harmonic fit
(``tensorbem.multipole2d.fit_ring``) of the BEM exterior potential on a ring
of radius ``ring_factor * a``.

Reference (Morse & Feshbach, Methods of Theoretical Physics, ch. 7; Jackson,
Classical Electrodynamics):

    u = phi_a - E0 x + E0 a^2 x/(x^2 + y^2)
    =>  A_1 = E0 a^2  [V*m],   induced dipole moment per unit length
        p' = 2 pi eps0 E0 a^2  [C/m].

Reproduce:
    PYTHONPATH=src python3 benchmarks/BEM-2D-CYL-DIPOLE/run.py \
        --json benchmarks/BEM-2D-CYL-DIPOLE/results.json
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
from tensorbem.multipole2d import fit_ring, ring_angles  # noqa: E402
from tensorbem.solver import (  # noqa: E402
    evaluate_exterior_field,
    solve_laplace_exterior_dirichlet,
)

FIT_ORDER = 4          # harmonics n=1..4 kept in the ring fit
N_ANGLES = 128         # angular samples on each fit ring
SENSITIVITY_RINGS = (2.0, 3.0, 4.0)  # r/a rings for the ring-sensitivity check


def solve_level(panels: int, a: float, E0: float, phi_a: float) -> dict:
    """One mesh level: solve, evaluate on the primary ring, fit A_1."""
    mesh = regular_polygon(panels, a)
    centers = mesh.centers
    # Perturbation boundary data: u'|_Gamma = phi_a + E0 x (see module doc).
    boundary_values = phi_a + E0 * centers[:, 0]
    result = solve_laplace_exterior_dirichlet(mesh, boundary_values)

    angles = ring_angles(N_ANGLES)
    r_fit = 3.0 * a
    points = np.column_stack((r_fit * np.cos(angles), r_fit * np.sin(angles)))
    field = evaluate_exterior_field(mesh, result, points)
    fit = fit_ring(field.potential, r_fit, angles, order=FIT_ORDER)

    return {
        "panels": int(panels),
        "h_max_over_a": float(np.max(mesh.lengths) / a),
        "condition_number": float(result.condition_number),
        "residual_l2": float(result.residual_l2),
        "A1_V_m": float(fit.cos_strength(1)),
        "B1_V_m": float(fit.sin_strength(1)),
        "A2_V_m": float(fit.cos_strength(2)),
        "A3_V_m": float(fit.cos_strength(3)),
        "A4_V_m": float(fit.cos_strength(4)),
        "fit_rms_residual_V": float(fit.rms_residual),
        "fit_condition_number": float(fit.condition_number),
        "fit_ring_radius_over_a": 3.0,
    }


def ring_sensitivity(panels: int, a: float, E0: float, phi_a: float) -> list[dict]:
    """A_1 from the same BEM solution fitted on rings at r/a = 2, 3, 4."""
    mesh = regular_polygon(panels, a)
    centers = mesh.centers
    boundary_values = phi_a + E0 * centers[:, 0]
    result = solve_laplace_exterior_dirichlet(mesh, boundary_values)

    out = []
    for ring in SENSITIVITY_RINGS:
        r_fit = ring * a
        angles = ring_angles(N_ANGLES)
        points = np.column_stack((r_fit * np.cos(angles), r_fit * np.sin(angles)))
        field = evaluate_exterior_field(mesh, result, points)
        fit = fit_ring(field.potential, r_fit, angles, order=FIT_ORDER)
        out.append(
            {
                "ring_radius_over_a": ring,
                "A1_V_m": float(fit.cos_strength(1)),
                "fit_rms_residual_V": float(fit.rms_residual),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=str(HERE / "results.json"))
    args = parser.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    a = float(p["a_m"])
    E0 = float(p["E0_V_per_m"])
    eps0 = float(p["eps0_F_per_m"])
    phi_a = 0.0  # conductor potential is arbitrary; A_1 is independent of it
    ladder_panels = [int(n) for n in p["panels"]]

    ref_A1 = E0 * a**2
    ref_p = 2.0 * math.pi * eps0 * ref_A1

    t_start = time.perf_counter()
    ladder = [solve_level(n, a, E0, phi_a) for n in ladder_panels]
    for row in ladder:
        row["rel_error_A1"] = abs(row["A1_V_m"] - ref_A1) / abs(ref_A1)
        row["p_prime_C_per_m"] = 2.0 * math.pi * eps0 * row["A1_V_m"]
        row["rel_error_p_prime"] = abs(row["p_prime_C_per_m"] - ref_p) / abs(ref_p)
    wall = time.perf_counter() - t_start

    finest = ladder[-1]
    # Convergence order from the last three ladder levels (h ~ 1/N).
    orders = []
    for i in range(2, len(ladder)):
        e_hi = ladder[i]["rel_error_A1"]
        e_lo = ladder[i - 1]["rel_error_A1"]
        if e_hi > 0.0 and e_lo > 0.0:
            orders.append(
                math.log(e_lo / e_hi)
                / math.log(ladder[i]["panels"] / ladder[i - 1]["panels"])
            )

    sensitivity = ring_sensitivity(ladder_panels[-1], a, E0, phi_a)
    for row in sensitivity:
        row["rel_error_A1"] = abs(row["A1_V_m"] - ref_A1) / abs(ref_A1)

    verdict = "PASS" if finest["rel_error_A1"] <= float(case["tolerance"]["rel_tol"]) else "FAIL"

    results = {
        "case": case["code"],
        "verdict": verdict,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "reference": {
            "A1_V_m": ref_A1,
            "p_prime_C_per_m": ref_p,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "tolerance": case["tolerance"],
        "ladder": ladder,
        "convergence_order_last3": orders,
        "ring_sensitivity_finest": sensitivity,
        "derived": {
            "phi_a_V": phi_a,
            "fit_order": FIT_ORDER,
            "fit_ring_samples": N_ANGLES,
        },
    }
    out = Path(args.json)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(
        {
            "verdict": verdict,
            "A1_finest": finest["A1_V_m"],
            "ref_A1": ref_A1,
            "rel_error_finest": finest["rel_error_A1"],
            "rel_tol": float(case["tolerance"]["rel_tol"]),
            "wall_seconds": wall,
            "results": str(out),
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
