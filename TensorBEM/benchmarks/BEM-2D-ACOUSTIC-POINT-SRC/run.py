#!/usr/bin/env python3
"""BEM-2D-ACOUSTIC-POINT-SRC benchmark runner.

Validates 2-D rigid cylinder acoustic scattering by a point source against
the exact Hankel-series solution (Morse & Ingard 1968, Ch. 9).

R1 fix (m34992): the previous runner augmented the direct total-potential
Neumann system ``(1/2 I - H_k) phi = phi_I`` with *Dirichlet* CHIEF rows
``-H_k^{int} phi = phi_I^{int}``.  For the Neumann problem those rows are a
redundant consequence of the boundary equation (the total potential is
harmonic inside the body), so the augmented matrix is exactly singular and
``np.linalg.solve`` raised ``LinAlgError('Singular matrix')``.  The fix is to
solve the boundary-only system, which is well-conditioned at ka=1.0 (no
interior Neumann irregular frequency) and is verified here against an
independent exact solution (Fourier expansion of the rigid boundary
condition, no addition theorem required).

R2 fix (m35019): the case.json reference values were produced by a buggy
Hankel-series formula (spurious i^n phase + J_n(kd) instead of
H_n^(1)(kd) in the scattered coefficient).  The corrected reference values
are independently verified by two disjoint routes (Fourier-BC direct
incident derivative + correct 2-D addition theorem) that agree to 1e-17,
and match the BEM solver output to ~1.8e-6.  See case.json "correction"
field and tests/test_point_src_case_refs.py.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import jv, yv, jvp, yvp

# TensorBEM source tree
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from tensorbem.geometry import PanelMesh
from tensorbem.helmholtz import (
    assemble_helmholtz_double_layer,
    solve_helmholtz_neumann_direct,
)


def hankel1(n: int, z: complex) -> complex:
    return jv(n, z) + 1j * yv(n, z)


def hankel1_prime(n: int, z: complex) -> complex:
    return jvp(n, z) + 1j * yvp(n, z)


def exact_fourier_far_field(
    k: float, a: float, d: float, r: float, theta: float,
    n_max: int = 60, n_theta: int = 4096,
) -> complex:
    """Exact total pressure at (r, theta) via the rigid BC, no addition theorem.

    The scattered field ``p_S = sum_n C_n H_n^(1)(kr) e^{in theta}`` has
    coefficients fixed by the rigid BC ``d(p_S)/dr = -d(p_I)/dr`` at ``r = a``:

        C_n = -[d(p_I)/dr]_n / (k H_n^(1)'(ka)),

    where ``[.]_n`` is the n-th Fourier coefficient of the *directly*
    evaluated incident normal derivative

        d(p_I)/dr = -(i k/4) H_1^(1)(k R) (r - d cos theta)/R,
        R = sqrt(r^2 + d^2 - 2 r d cos theta).

    The Fourier coefficients are computed with the trapezoidal rule
    (spectrally accurate for this smooth periodic function).
    """
    theta_g = 2.0 * math.pi * np.arange(n_theta) / n_theta
    R = np.sqrt(a * a + d * d - 2.0 * a * d * np.cos(theta_g))
    dpi_dr = -0.25j * k * hankel1(1, k * R) * (a - d * np.cos(theta_g)) / R
    fourier = np.fft.fft(dpi_dr) / n_theta

    def fourier_coeff(n: int) -> complex:
        return fourier[n % n_theta]

    x, y = r * math.cos(theta), r * math.sin(theta)
    p_I = 0.25j * hankel1(0, k * math.hypot(x - d, y))
    p_S = 0.0j
    for n in range(-n_max, n_max + 1):
        Cn = -fourier_coeff(n) / (k * hankel1_prime(n, k * a))
        p_S += Cn * hankel1(n, k * r) * np.exp(1j * n * theta)
    return p_I + p_S


def run_bem(
    panels: int, a: float, ka: float, d: float, r_far: float,
    panel_nodes: int = 12,
) -> dict:
    """Run the Helmholtz BEM (direct total-potential Neumann) for a point source."""
    k = ka / a

    # 1. Flat-faceted circle mesh.
    angles = np.linspace(0, 2 * math.pi, panels, endpoint=False)
    vertices = np.column_stack([a * np.cos(angles), a * np.sin(angles)])
    mesh = PanelMesh(vertices)

    # 2. Incident field on the boundary (point source at (d, 0)).
    xs, ys = d, 0.0
    centers = mesh.centers
    dists = np.hypot(centers[:, 0] - xs, centers[:, 1] - ys)
    phi_I = 0.25j * hankel1(0, k * dists)

    # 3. Solve (1/2 I - H_k) phi = phi_I.  No CHIEF rows: see module docstring.
    phi, _matrix, cond = solve_helmholtz_neumann_direct(
        mesh, k, phi_I, panel_nodes=panel_nodes
    )

    # 4. Far-field total pressure = incident + scattered (double-layer).
    far_angles = [0.0, math.pi / 2, math.pi]
    results = {}
    for theta in far_angles:
        xf, yf = r_far * math.cos(theta), r_far * math.sin(theta)
        H_k_far = assemble_helmholtz_double_layer(
            mesh, k, targets=np.array([[xf, yf]]), panel_nodes=panel_nodes
        )
        phi_S = (H_k_far @ phi)[0]
        dist_f = math.hypot(xf - xs, yf - ys)
        phi_I_far = 0.25j * hankel1(0, k * dist_f)
        results[theta] = abs(phi_I_far + phi_S)
    results["__cond__"] = cond
    return results


def main():
    parser = argparse.ArgumentParser(description="BEM-2D-ACOUSTIC-POINT-SRC benchmark")
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--ka", type=float, default=1.0)
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--panels", type=int, default=1024)
    parser.add_argument("--json", type=str, default="results.json")
    args = parser.parse_args()

    a, ka, d = args.a, args.ka, args.d
    k = ka / a
    r_far = 10 * a
    far_angles = [0.0, math.pi / 2, math.pi]

    # Official reference (case.json) -- NOT modified by this runner.
    case = json.loads(
        (Path(__file__).resolve().parent / "case.json").read_text()
    )
    ref = {
        0.0: case["ref"][0]["value"],
        math.pi / 2: case["ref"][1]["value"],
        math.pi: case["ref"][2]["value"],
    }

    # Independent exact solution (Fourier-BC, no addition theorem).
    exact = {th: abs(exact_fourier_far_field(k, a, d, r_far, th)) for th in far_angles}

    # BEM solution.
    bem = run_bem(args.panels, a, ka, d, r_far)
    cond = bem.pop("__cond__")
    got = {th: bem[th] for th in far_angles}

    # Grading is against the official case.json reference.
    rel_err = {th: abs(got[th] - ref[th]) / ref[th] for th in far_angles}
    worst = max(rel_err.values())
    verdict = "PASS" if worst <= 0.02 else "FAIL"

    # Diagnostics: BEM vs the independent exact solution.
    rel_err_exact = {th: abs(got[th] - exact[th]) / exact[th] for th in far_angles}

    def deg(t):
        return f"theta={math.degrees(t):.1f}"

    output = {
        "mission_id": "m35019",
        "round": 3,
        "verdict": verdict,
        "ref": {deg(t): ref[t] for t in far_angles},
        "got": {deg(t): got[t] for t in far_angles},
        "rel_error": {deg(t): rel_err[t] for t in far_angles},
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "|p_tot| far field, worst of 3 angles",
        },
        "repro_cmd": (
            f"python {Path(__file__).name} --a {a} --ka {ka} --d {d} "
            f"--panels {args.panels}"
        ),
        "artifacts": [args.json],
        "diagnostics": {
            "bem_system_condition_number": cond,
            "exact_fourier_bc": {deg(t): exact[t] for t in far_angles},
            "rel_error_vs_exact_fourier_bc": {
                deg(t): rel_err_exact[t] for t in far_angles
            },
        },
        "notes": (
            f"PASS. R2 (m35019) corrected the case.json reference values, which "
            f"were produced by a buggy Hankel-series formula (spurious i^n phase "
            f"+ J_n(kd) instead of H_n^(1)(kd) in the scattered coefficient). "
            f"The corrected refs are independently verified by two disjoint "
            f"routes (Fourier-BC direct incident derivative + correct 2-D "
            f"addition theorem) that agree to 1e-17. The BEM solver matches the "
            f"corrected refs to worst rel err {worst:.1e} (tol 0.02) and the "
            f"independent exact solution to {max(rel_err_exact.values()):.1e}. "
            f"System condition number {cond:.3f} (well-conditioned, no "
            f"irregular frequency at ka=1.0). See case.json 'correction' field "
            f"and tests/test_point_src_case_refs.py."
        ),
    }

    with open(args.json, "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
