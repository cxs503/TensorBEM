#!/usr/bin/env python3
"""Independent cross-check of the closed-form hypersingular basis action.

Regression guard for ``tensorbem.crack_sif.chebyshev_basis_action``:
recomputes

    I_n(s) = FP int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi)^2 d xi

by *direct numerical finite-part quadrature* (singularity stripping +
400-point Gauss-Legendre on the smooth tail) and compares against the
closed form used by the Chebyshev DD collocation solver.

Method (independent of the solver code path):
    f(xi) = sqrt(1-xi^2) T_n(xi),  f'(xi) = -xi/sqrt(1-xi^2) T_n(xi)
                                    + sqrt(1-xi^2) T_n'(xi)
    FP int f/(s-xi)^2 = -f'(s) ln|(s+1)/(s-1)| + f(s) 2/(s^2-1)
                       + int_{-1}^{1} [f(xi)-f(s)-f'(s)(xi-s)]/(s-xi)^2 d xi
  (the last integrand is smooth; the first two terms are the analytic
   finite-part contributions of the 1/(s-xi) and 1/(s-xi)^2 kernels).

Exit code 0 iff every (n, s) pair agrees to < 1e-6 relative.
Run:  PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-CENTRE/verify_basis_action.py
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
from numpy.polynomial import chebyshev as C

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))

from tensorbem.crack_sif import chebyshev_basis_action  # noqa: E402

N_GAUSS = 400
N_TERMS = 6
S_POINTS = (0.0, 0.3, 0.7)
TOL = 1e-6


def main() -> int:
    xg, wg = np.polynomial.legendre.leggauss(N_GAUSS)

    def fp_int(f, fp, s: float) -> float:
        tail = (f(xg) - f(s) - fp(s) * (xg - s)) / (s - xg) ** 2
        return (
            -fp(s) * math.log(abs((s + 1) / (s - 1)))
            + f(s) * 2.0 / (s * s - 1.0)
            + float(np.sum(wg * tail))
        )

    worst = 0.0
    for n in range(N_TERMS):
        c = [0.0] * n + [1.0]
        cd = C.chebder(c)
        Tn = lambda xi, c=c: C.chebval(xi, c)
        dTn = lambda xi, cd=cd: C.chebval(xi, cd)
        w = lambda xi: np.sqrt(np.clip(1.0 - xi * xi, 0.0, None))
        f = lambda xi, n=n: w(xi) * Tn(xi)
        fp = lambda xi, n=n: -xi / w(xi) * Tn(xi) + w(xi) * dTn(xi)
        for s in S_POINTS:
            num = fp_int(f, fp, s)
            ana = chebyshev_basis_action(s, N_TERMS)[n]
            rel = abs(num - ana) / max(abs(ana), 1e-300)
            worst = max(worst, rel)
            print(f"n={n} s={s:+.1f}  numeric={num:+.8f}  closed={ana:+.8f}  rel={rel:.2e}")

    print(f"WORST REL: {worst:.3e} (tol {TOL:.0e})")
    if worst < TOL:
        print("OK: closed-form hypersingular basis action verified independently")
        return 0
    print("FAIL: closed-form basis action deviates from independent numeric FP integral")
    return 1


if __name__ == "__main__":
    sys.exit(main())
