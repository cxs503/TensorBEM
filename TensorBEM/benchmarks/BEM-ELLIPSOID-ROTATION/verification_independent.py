#!/usr/bin/env python3
"""Independent verification of the Lamb-Newman rotational added moments.

This script does NOT import ``tensorbem.analytic``.  It verifies the three
reference values (A44, A55, A66) of case.json by two routes:

1. Lamb's shape factors alpha_i from their defining integral, evaluated with
   high-order Gauss-Legendre quadrature, plugged into the Lamb (1932) sec. 115
   / Newman (1977) eq. 4.132 closed form.
2. A completely independent potential-flow route: for rotation about axis i
   the exact exterior velocity potential is the decaying ellipsoidal harmonic
   Phi = K * y*z * F(lambda), with F(lambda) = int_lambda^inf ds /
   ((b^2+s)(c^2+s) Delta(s)).  The constant K is fixed from the kinematic
   boundary condition on the surface; the added moment follows from the
   kinetic-energy identity A_ii = -rho * int_S Phi * (v . n) dS (unit angular
   velocity).  The surface integral is done by Gauss-Legendre quadrature.

Usage:
    python3 benchmarks/BEM-ELLIPSOID-ROTATION/verification_independent.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

A, B, C = 1.5, 1.0, 0.75
RHO = 1025.0


# ---------------------------------------------------------------------------
# Route 1: alpha integrals + closed form
# ---------------------------------------------------------------------------
def _linf_transform(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map t in [0,1) to s = t/(1-t) in [0,inf); return (s, ds/dt)."""
    s = t / (1.0 - t)
    dsdt = 1.0 / (1.0 - t) ** 2
    return s, dsdt


def alpha_from_integral(axes: tuple[float, float, float], n: int = 400) -> np.ndarray:
    """alpha_i = a1*a2*a3 * int_0^inf ds / ((a_i^2+s) * Delta(s))."""
    x, w = leggauss(n)
    # t in (0,1) via Gauss-Legendre on [0,1]; avoid t=1 endpoint (open rule)
    t = 0.5 * (x + 1.0)
    wt = 0.5 * w
    s, dsdt = _linf_transform(t)
    a1, a2, a3 = axes
    delta = np.sqrt((a1 * a1 + s) * (a2 * a2 + s) * (a3 * a3 + s))
    out = np.empty(3)
    for i, ai in enumerate(axes):
        integrand = dsdt / ((ai * ai + s) * delta)
        out[i] = a1 * a2 * a3 * float(np.sum(wt * integrand))
    return out


def closed_form(axes: tuple[float, float, float], rho: float, alpha: np.ndarray) -> np.ndarray:
    """Lamb (1932) sec. 115 / Newman (1977) eq. 4.132."""
    volume = 4.0 / 3.0 * math.pi * axes[0] * axes[1] * axes[2]
    res = np.zeros(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        aj2, ak2 = axes[j] ** 2, axes[k] ** 2
        diff = aj2 - ak2
        num = diff * diff * (alpha[k] - alpha[j])
        den = 2.0 * diff + (aj2 + ak2) * (alpha[j] - alpha[k])
        res[i] = 0.2 * rho * volume * num / den
    return res


# ---------------------------------------------------------------------------
# Route 2: potential-flow energy integral with ellipsoidal harmonics
# ---------------------------------------------------------------------------
def _F_lambda(lam: float, axes: tuple[float, float, float], j: int, k: int,
              n: int = 400) -> float:
    """F(lam) = int_lam^inf ds / ((a_j^2+s)(a_k^2+s) Delta(s))."""
    a1, a2, a3 = axes
    aj2, ak2 = axes[j] ** 2, axes[k] ** 2
    # map u in [0,1] -> s = lam + u/(1-u)
    x, w = leggauss(n)
    u = 0.5 * (x + 1.0)
    wu = 0.5 * w
    s = lam + u / (1.0 - u)
    dsdu = 1.0 / (1.0 - u) ** 2
    delta = np.sqrt((a1 * a1 + s) * (a2 * a2 + s) * (a3 * a3 + s))
    integrand = dsdu / ((aj2 + s) * (ak2 + s) * delta)
    return float(np.sum(wu * integrand))


def added_moment_energy(axes: tuple[float, float, float], rho: float,
                        i: int, n_theta: int = 200, n_phi: int = 400) -> float:
    """A_ii by the kinetic-energy surface integral for rotation about axis i."""
    a, b, c = axes
    j, k = (i + 1) % 3, (i + 2) % 3

    F0 = _F_lambda(0.0, axes, j, k)
    # F'(0) = -1 / ((a_j^2)(a_k^2) Delta(0))
    delta0 = a * b * c
    Fp0 = -1.0 / (axes[j] ** 2 * axes[k] ** 2 * delta0)

    # K from the boundary condition on the surface (constant ratio, see notes)
    # ratio = [F0*(1/aj^2 + 1/ak^2) + 2*Fp0] / (1/ak^2 - 1/aj^2)   (for i = 0)
    # generalise by permutation of axes below
    xg, wg = leggauss(n_theta)
    theta = 0.5 * math.pi * (xg + 1.0)
    wt = 0.5 * math.pi * wg
    xp, wp = leggauss(n_phi)
    phi = math.pi * (xp + 1.0)
    wpf = math.pi * wp

    # Build points in the original (a,b,c) frame, permuting so that i is x
    ax = [a, b, c]
    # rotate index order: (i, j, k) -> (a_i, a_j, a_k)
    A_, B_, C_ = ax[i], ax[j], ax[k]
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    WT, WPF = np.meshgrid(wt, wpf, indexing="ij")
    X = A_ * np.sin(TH) * np.cos(PH)
    Y = B_ * np.sin(TH) * np.sin(PH)
    Z = C_ * np.cos(TH)

    # surface area element
    dS = B_ * C_ * np.abs(np.sin(TH)) * np.sqrt(
        (np.sin(TH) * np.cos(PH)) ** 2 + (np.sin(TH) * np.sin(PH)) ** 2
        + (np.cos(TH)) ** 2
    ) * 1.0  # placeholder; exact below
    # exact dS for (A sin t cos p, B sin t sin p, C cos t):
    E = (B_ ** 2 * C_ ** 2 * np.sin(TH) ** 2 * np.cos(PH) ** 2
         + A_ ** 2 * C_ ** 2 * np.sin(TH) ** 2 * np.sin(PH) ** 2
         + A_ ** 2 * B_ ** 2 * np.cos(TH) ** 2) ** 0.5
    dS = np.sin(TH) * E

    # normal (outward) = (X/A^2, Y/B^2, Z/C^2)/|q|
    qx, qy, qz = X / A_ ** 2, Y / B_ ** 2, Z / C_ ** 2
    qnorm = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    nx, ny, nz = qx / qnorm, qy / qnorm, qz / qnorm

    # velocity for unit rotation about x (axis i): v = (0, -Z, Y)
    vn = (-Z) * ny + Y * nz

    # potential Phi = K*Y*Z*F(lam); on surface lam=0, Phi = K*Y*Z*F0
    # encode K through the normal derivative:
    dPhidn = np.empty_like(X)
    # nablagrad(yz) = (0, Z, Y); grad(lam).n = 2|q|/Sigma, Sigma = X^2/A^4+...
    Sigma = X ** 2 / A_ ** 4 + Y ** 2 / B_ ** 4 + Z ** 2 / C_ ** 4
    grad_yz_n = (Z * ny + Y * nz)
    dlam_dn = 2.0 * qnorm / Sigma
    dPhidn_unitK = F0 * grad_yz_n + Y * Z * Fp0 * dlam_dn
    # K such that dPhidn = vn
    ratio = vn / dPhidn_unitK
    K = float(np.sum(WT * WPF * ratio * dS) / np.sum(WT * WPF * dS))

    Phi = K * Y * Z * F0
    # kinetic energy identity: A = -rho * int Phi * dPhidn dS  (unit Omega)
    integrand = Phi * vn * dS
    integral = float(np.sum(WT * WPF * integrand))
    return -rho * integral


def main() -> None:
    axes = (A, B, C)
    volume = 4.0 / 3.0 * math.pi * A * B * C
    alpha = alpha_from_integral(axes, n=200)
    alpha_fine = alpha_from_integral(axes, n=400)
    cf = closed_form(axes, RHO, alpha_fine)

    energy = np.array([
        added_moment_energy(axes, RHO, i) for i in range(3)
    ])

    case = json.loads((Path(__file__).parent / "case.json").read_text())
    ref_case = [entry["value"] for entry in case["ref"]]

    out = {
        "axes": list(axes),
        "density": RHO,
        "volume": volume,
        "alpha": alpha_fine.tolist(),
        "alpha_sum": float(np.sum(alpha_fine)),
        "alpha_quad_convergence_abs_diff": float(np.max(np.abs(alpha_fine - alpha))),
        "route1_closed_form_quadrature": cf.tolist(),
        "route2_potential_energy": energy.tolist(),
        "case_json_ref": ref_case,
        "rel_diff_numeric_vs_case": (np.abs(cf - np.array(ref_case))
                                     / np.abs(ref_case)).tolist(),
        "rel_diff_energy_vs_case": (np.abs(energy - np.array(ref_case))
                                    / np.abs(ref_case)).tolist(),
        "rel_diff_energy_vs_closedform": (np.abs(energy - cf)
                                          / np.abs(cf)).tolist(),
    }
    print(json.dumps(out, indent=2))
    outp = Path(__file__).parent / "independent_ref_verification.json"
    outp.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
