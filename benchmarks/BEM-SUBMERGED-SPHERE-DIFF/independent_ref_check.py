#!/usr/bin/env python3
"""Independent from-scratch verification of the Thorne/Wang/Linton multipole
reference used by BEM-SUBMERGED-SPHERE-DIFF (audit m35028, R1 re-review).

This script re-implements the submerged-sphere spherical-multipole solution
from the published equations (R. C. Thorne 1953; S. Wang 1986; C. M. Linton
& P. McIver 1991, deep-water limit) with an *independent* code path:

  * Ei(beta) via its own convergent series (gamma + ln x + sum x^k/(k k!)),
    not the repo's exponential_integral;
  * the L_n(beta) series with its own factorial recurrence;
  * its own matrix assembly / solve / force extraction.

It then compares the six reference exciting-force magnitudes
(|Fx|, |Fz| at ka in {0.5, 1.0, 2.0}) against
tensorbem.analytic.submerged_sphere_wave_multipole (n_terms=20).

A from-scratch implementation that agrees to machine precision is strong
evidence the repo reference is a faithful implementation of the published
method (and not a hand-tuned / mocked number).

Run:  python benchmarks/BEM-SUBMERGED-SPHERE-DIFF/independent_ref_check.py
Exit 0 iff all six magnitudes agree to rel < 1e-9.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))

from tensorbem.analytic import submerged_sphere_wave_multipole  # noqa: E402

# --- case constants (identical to case.json) ---
RADIUS = 1.0
SUBMERGENCE = 2.0
DENSITY = 1025.0
GRAVITY = 9.80665
WAVE_AMP = 1.0
N_TERMS = 20
KA_VALUES = [0.5, 1.0, 2.0]
AGREE_TOL = 1.0e-9


def _ei_pos(x: float) -> float:
    """Ei(x) for x > 0 via the convergent series gamma + ln x + sum x^k/(k k!)."""
    gamma = 0.5772156649015328606
    s = gamma + math.log(x)
    term = 1.0
    for k in range(1, 300):
        term *= x / k
        s += term / k
        if abs(term / k) < 1.0e-17 * abs(s):
            break
    return s


def _l_func(beta: float, n: int) -> complex:
    """L_n(beta) = sum_{j=0}^n (j-1)!/beta^j, j=0 term = -e^-b Ei(b) + i pi e^-b."""
    l0 = -math.exp(-beta) * _ei_pos(beta) + 1j * math.pi * math.exp(-beta)
    s = l0
    fact = 1.0  # (j-1)! at j=1 is 0! = 1
    for j in range(1, n + 1):
        s += fact / beta**j
        fact *= j  # advance to j! for the next iteration
    return s


def _multipole_forces(ka: float) -> tuple[complex, complex]:
    """Return (Fx, Fz) exciting forces from an independent multipole solve."""
    a = RADIUS
    f = SUBMERGENCE
    nu = ka / a
    omega = math.sqrt(GRAVITY * nu)
    beta = 2.0 * nu * f
    N = N_TERMS
    L = [_l_func(beta, n) for n in range(2 * N + 4)]
    fac = [math.factorial(k) for k in range(2 * N + 4)]
    base = -(1j * GRAVITY * WAVE_AMP / omega) * math.exp(-nu * f)

    def solve(m: int) -> complex:
        degs = list(range(m, N + 1))
        G = np.zeros((len(degs), len(degs)), dtype=np.complex128)
        for i, p in enumerate(degs):
            for j, n in enumerate(degs):
                sgn = -1.0 if (n + p) % 2 else 1.0
                G[i, j] = (sgn / (fac[n - m] * fac[p + m])) * (
                    fac[n + p] / (2.0 * f / a) ** (n + p + 1)
                    + 2.0 * ka ** (n + p + 1) * L[n + p]
                )
        S = np.eye(len(degs), dtype=np.complex128)
        for i, p in enumerate(degs):
            S[i, :] -= (p / (p + 1.0)) * G[i, :]
        binc = [
            base * (1 if m == 0 else 2) * (1j**m) * ((-1) ** (p + m)) * ka**p / fac[p + m]
            for p in degs
        ]
        rhs = [(p / (p + 1.0)) * b for p, b in zip(degs, binc)]
        d = np.linalg.solve(S, rhs)
        i1 = degs.index(1)
        phi1 = binc[i1] + d[i1] + (G @ d)[i1]
        area = (-4.0 * math.pi * a * a / 3.0) if m == 0 else (4.0 * math.pi * a * a / 3.0)
        return -1j * omega * DENSITY * area * phi1

    return solve(1), solve(0)  # (Fx, Fz)


def main() -> int:
    rows = []
    worst = 0.0
    for ka in KA_VALUES:
        fx_scr, fz_scr = _multipole_forces(ka)
        ref = submerged_sphere_wave_multipole(
            ka,
            radius=RADIUS,
            submergence=SUBMERGENCE,
            amplitude=WAVE_AMP,
            density=DENSITY,
            gravity=GRAVITY,
            n_terms=N_TERMS,
        )
        fx_ref = complex(ref.excitation_force_x)
        fz_ref = complex(ref.excitation_force_z)
        e_fx = abs(abs(fx_scr) - abs(fx_ref)) / abs(fx_ref)
        e_fz = abs(abs(fz_scr) - abs(fz_ref)) / abs(fz_ref)
        worst = max(worst, e_fx, e_fz)
        rows.append(
            {
                "ka": ka,
                "abs_fx_scratch": abs(fx_scr),
                "abs_fz_scratch": abs(fz_scr),
                "abs_fx_repo": abs(fx_ref),
                "abs_fz_repo": abs(fz_ref),
                "rel_err_fx": e_fx,
                "rel_err_fz": e_fz,
            }
        )
    ok = worst < AGREE_TOL
    print(f"worst rel err (scratch vs repo multipole): {worst:.3e}  (tol {AGREE_TOL:.0e})")
    for r in rows:
        print(
            f"  ka={r['ka']:.1f}: |Fx| {r['abs_fx_scratch']:.6f} vs {r['abs_fx_repo']:.6f} "
            f"(rel {r['rel_err_fx']:.2e}); |Fz| {r['abs_fz_scratch']:.6f} vs "
            f"{r['abs_fz_repo']:.6f} (rel {r['rel_err_fz']:.2e})"
        )
    print("INDEPENDENT REF CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
