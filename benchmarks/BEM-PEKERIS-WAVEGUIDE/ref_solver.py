"""Independent exact reference for BEM-PEKERIS-WAVEGUIDE (m30778).

Solves the Pekeris two-layer trapped-mode dispersion relation FROM SCRATCH
(no tensorbem import, so it is an independent implementation of the "exact
eigenfunction solution" the spec cites):

    tan(k_z H) = -(rho2/rho1) (k_z / alpha)
    k_z   = sqrt(k1^2 - k_r^2)          (vertical wavenumber, water)
    alpha = sqrt(k_r^2 - k2^2)          (decay, half-space)
    k1 = 2 pi f / c1,  k2 = 2 pi f / c2

Trapped modes: k_r in (k2, k1), i.e. k_z in (0, kz_max), kz_max = sqrt(k1^2-k2^2).
The surface mode k_r = k1 (k_z = 0) is a degenerate root (0 = 0) with no vertical
structure and is excluded, matching the module's convention.

Roots are found by a dense sign-change scan in k_z polished with Brent's method.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq


def dispersion_residual(kz: float, k1: float, k2: float, H: float, b: float) -> float | None:
    """W(kz) = kz cos(kz H) + b gamma sin(kz H), b = rho1/rho2, gamma = sqrt(kr^2-k2^2).

    Zeros of W are exactly the zeros of tan(kz H) + (rho2/rho1)(kz/gamma) = 0.
    Returns None outside the trapped window (kr^2 <= k2^2).
    """
    kr2 = k1 * k1 - kz * kz
    if kr2 <= k2 * k2:
        return None
    kr = math.sqrt(kr2)
    gamma = math.sqrt(kr * kr - k2 * k2)
    return kz * math.cos(kz * H) + b * gamma * math.sin(kz * H)


def solve_modes(
    f: float,
    H: float,
    c1: float,
    c2: float,
    rho1: float,
    rho2: float,
    n_scan: int = 200000,
) -> dict:
    """All trapped-mode wavenumbers at frequency f.

    Returns dict with k1, k2, n_trapped, kr (descending), kr_over_k1 (descending).
    """
    k1 = 2.0 * math.pi * f / c1
    k2 = 2.0 * math.pi * f / c2
    b = rho1 / rho2
    kz_max = math.sqrt(max(k1 * k1 - k2 * k2, 0.0))
    if kz_max <= 0.0:
        return {"k1": k1, "k2": k2, "n_trapped": 0, "kr": [], "kr_over_k1": []}

    def res(kz: float) -> float:
        v = dispersion_residual(kz, k1, k2, H, b)
        assert v is not None
        return v

    grid = np.linspace(kz_max * 1e-10, kz_max * (1.0 - 1e-10), n_scan + 1)
    vals = np.array([res(float(kz)) for kz in grid])
    roots: list[float] = []
    for i in range(n_scan):
        a, bb = float(grid[i]), float(grid[i + 1])
        va, vb = vals[i], vals[i + 1]
        if va == 0.0:
            roots.append(a)
        elif va * vb < 0.0:
            roots.append(brentq(res, a, bb, xtol=1e-18, rtol=8.9e-16, maxiter=300))
    uniq: list[float] = []
    for r in sorted(roots):
        if r < 1e-9 * kz_max:  # drop the kz->0 surface mode
            continue
        if not uniq or abs(r - uniq[-1]) > 1e-12 * kz_max:
            uniq.append(r)
    krs = sorted((math.sqrt(k1 * k1 - kz * kz) for kz in uniq), reverse=True)
    return {
        "k1": k1,
        "k2": k2,
        "n_trapped": len(krs),
        "kr": krs,
        "kr_over_k1": [kr / k1 for kr in krs],
    }


if __name__ == "__main__":
    # quick self-check with the spec case
    for f in (20.0, 100.0, 200.0, 400.0):
        d = solve_modes(f, 100.0, 1500.0, 1600.0, 1000.0, 1800.0)
        print(f"f={f:6.1f} Hz  n_trapped={d['n_trapped']}  "
              f"kr/k1[0]={d['kr_over_k1'][0] if d['kr_over_k1'] else float('nan'):.9f}")
