#!/usr/bin/env python3
"""Independent cross-check for BEM-2D-CYL-DIPOLE (audit m29815).

Deliberately uses a DIFFERENT extraction route than run.py so the audit does
not just re-execute the same code path:

* run.py  : fit_ring (least-squares, order 4, 128 samples) -> cos_strength(1)
* this one: direct Fourier projection
            A_1 = r * (1/pi) * integral_0^{2pi} u(r,theta) cos(theta) dtheta
            evaluated with the PERIODIC trapezoid rule (2*pi*mean, which is
            the correct quadrature for a function sampled on [0,2pi) without
            the duplicated endpoint), on rings r = 2a and r = 4a with 256
            samples, plus a pointwise comparison of the BEM exterior
            perturbation potential against the closed-form analytic
            perturbation u' = phi_a + E0 a^2 x/(x^2+y^2) on an annulus.

NOTE (audit finding): the first version of this script used np.trapezoid on
the non-closed sampling [0, 2pi*(N-1)/N], which under-integrates a periodic
function by ~0.4% (it does not close the loop back to theta=0).  The correct
periodic quadrature is 2*pi*mean(y) = (2*pi/N)*sum(y).  This is recorded as
an audit lesson, not as a defect in run.py (run.py uses lstsq, not trapezoid).

The analytic reference (Morse & Feshbach ch.7 / Jackson):
    u(r,theta) = phi_a - E0 r cos(theta) + E0 a^2 cos(theta)/r
    A_1 = E0 a^2 = 1.0 V*m ;  p' = 2 pi eps0 E0 a^2.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.geometry import regular_polygon
from tensorbem.solver import (
    evaluate_exterior_field,
    solve_laplace_exterior_dirichlet,
)

# --- parameters (must match case.json) ---
a = 1.0
E0 = 1.0
phi_a = 0.0
eps0 = 8.8541878128e-12
N = 256

# --- analytic reference ---
ref_A1 = E0 * a**2
ref_p = 2.0 * math.pi * eps0 * ref_A1


def analytic_perturbation(x, y):
    """u' = u - u_inf = phi_a + E0 a^2 x/(x^2+y^2)  (the BEM solves this)."""
    r2 = x**2 + y**2
    return phi_a + E0 * a**2 * x / r2


def solve_and_eval():
    mesh = regular_polygon(N, a)
    centers = mesh.centers
    boundary_values = phi_a + E0 * centers[:, 0]
    result = solve_laplace_exterior_dirichlet(mesh, boundary_values)
    return mesh, result


def main() -> dict:
    mesh, result = solve_and_eval()

    # --- Route B1: direct Fourier projection on rings r = 2a and r = 4a ---
    out = {}
    for ring in (2.0, 4.0):
        r_fit = ring * a
        n_samp = 256
        theta = 2.0 * math.pi * np.arange(n_samp) / n_samp
        pts = np.column_stack((r_fit * np.cos(theta), r_fit * np.sin(theta)))
        field = evaluate_exterior_field(mesh, result, pts)
        u = field.potential
        # A_1/r = (1/pi) * integral(u cos theta) dtheta; periodic trapezoid
        # on [0,2pi) = 2*pi*mean (closes the loop; np.trapezoid would NOT).
        A1_over_r = 2.0 * np.mean(u * np.cos(theta))
        A1 = A1_over_r * r_fit
        # pointwise check against the analytic perturbation on the same ring
        u_an = analytic_perturbation(pts[:, 0], pts[:, 1])
        out[f"ring_{int(ring)}a"] = {
            "A1_V_m": float(A1),
            "rel_error_A1": float(abs(A1 - ref_A1) / abs(ref_A1)),
            "max_abs_dev_V": float(np.max(np.abs(u - u_an))),
            "rms_dev_V": float(np.sqrt(np.mean((u - u_an) ** 2))),
        }

    # --- Route B2: pointwise annulus check 1.1a <= r <= 5a ---
    r_grid = np.linspace(1.1 * a, 5.0 * a, 60)
    th_grid = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    R, TH = np.meshgrid(r_grid, th_grid)
    X = R * np.cos(TH)
    Y = R * np.sin(TH)
    pts = np.column_stack((X.ravel(), Y.ravel()))
    field = evaluate_exterior_field(mesh, result, pts)
    u_bem = field.potential
    u_an = analytic_perturbation(pts[:, 0], pts[:, 1])
    dev = np.abs(u_bem - u_an)
    out["annulus"] = {
        "r_range": [1.1 * a, 5.0 * a],
        "n_points": int(pts.shape[0]),
        "max_abs_dev_V": float(np.max(dev)),
        "rms_dev_V": float(np.sqrt(np.mean(dev**2))),
        "p99_dev_V": float(np.percentile(dev, 99)),
    }

    # --- Route B3: p' from the independently fitted A1 ---
    A1_B = out["ring_2a"]["A1_V_m"]
    p_B = 2.0 * math.pi * eps0 * A1_B
    out["p_prime"] = {
        "p_prime_C_per_m": float(p_B),
        "ref_C_per_m": float(ref_p),
        "rel_error": float(abs(p_B - ref_p) / abs(ref_p)),
    }

    out["reference"] = {
        "A1_V_m": float(ref_A1),
        "p_prime_C_per_m": float(ref_p),
        "formula": "u = phi_a - E0 x + E0 a^2 x/(x^2+y^2); A_1 = E0 a^2; p' = 2 pi eps0 E0 a^2",
    }
    out["mesh"] = {"panels": N, "h_max_over_a": float(np.max(mesh.lengths) / a)}
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=2))
    ok = all(abs(v["rel_error_A1"]) <= 0.01 for v in r.values() if isinstance(v, dict) and "rel_error_A1" in v)
    print("INDEPENDENT_CROSSCHECK:", "PASS" if ok else "FAIL")
