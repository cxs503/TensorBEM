"""INDEPENDENT reference verification for BEM-HYDROELASTIC-PANEL-ADDED-MASS (m33688 R2).

Deliberately uses methods DIFFERENT from:
  * tensorbem.hydroelastic.rectangle_self_integral  (analytic polar 1-D reduction)
  * previous round verify_refs.py                    (Sobol QMC on the 4-fold integral)

Methods used here:
  1. I_rect via a SMOOTH 2-D Gauss-Legendre quadrature after the change of
     variables u = s^2, v = t^2 which removes the 1/r singularity of the
     autocorrelation form
         I = int_{-a}^{a} int_{-b}^{b} (a-|u|)(b-|v|)/sqrt(u^2+v^2) du dv.
     By even symmetry I = 16 * int_0^{sqrt(a)} int_0^{sqrt(b)}
         (a-s^2)(b-t^2) s t / sqrt(s^4+t^4) dt ds,
     whose integrand is bounded (st/sqrt(s^4+t^4) <= 1/sqrt(2) by AM-GM).
  2. I_rect via DIRECT 4-D Monte Carlo on the original 4-fold integral
         I = (ab)^2 * E[ 1/|r-r'| ],  r, r' ~ U([0,a]x[0,b]),
     with a large sample count and a reported standard error.
  3. Dry modal frequencies via an INDEPENDENT finite-difference biharmonic
     eigenvalue solve (C = -L L / h^2 with simply supported BCs w = 0 on the
     boundary, phi = laplacian(w) = 0), compared to the closed form
         omega_mn = sqrt(D/m'') * [ (m pi/a)^2 + (n pi/b)^2 ].

All three are independent of the TensorBEM closed-form code path.
"""
import json
import math

import numpy as np
from numpy.polynomial.legendre import leggauss

A_LEN, B_LEN, RHO = 1.0, 0.6, 1025.0
E, NU, H, RHO_P = 210e9, 0.3, 0.01, 7850.0
D = E * H ** 3 / (12.0 * (1.0 - NU ** 2))
M2 = RHO_P * H

SPEC = {
    "I_rect": 1.360243478719928,
    "A_rect_kg": 221.9017102829617,
    "omega_11": 583.5789963964897,
    "omega_21": 1047.00937588782,
}


# ---------------------------------------------------------------------------
# 1. smooth 2-D Gauss-Legendre quadrature
# ---------------------------------------------------------------------------
def i_rect_smooth2d(n):
    a, b = A_LEN, B_LEN
    nodes, weights = leggauss(n)
    s = 0.5 * (math.sqrt(a) * nodes + math.sqrt(a))
    w_s = 0.5 * math.sqrt(a) * weights
    t = 0.5 * (math.sqrt(b) * nodes + math.sqrt(b))
    w_t = 0.5 * math.sqrt(b) * weights
    # column/row broadcasting: S[i,j]=s[i], T[i,j]=t[j], weights aligned
    S = s[:, None]
    T = t[None, :]
    Ws = w_s[:, None]
    Wt = w_t[None, :]
    f = (a - S ** 2) * (b - T ** 2) * S * T / np.sqrt(S ** 4 + T ** 4)
    return 16.0 * float(np.sum(f * Ws * Wt))


# ---------------------------------------------------------------------------
# 2. direct 4-D Monte Carlo
# ---------------------------------------------------------------------------
def i_rect_mc4d(n, seed=33688):
    a, b = A_LEN, B_LEN
    rng = np.random.default_rng(seed)
    batch = 2 ** 20
    sums = []
    n_done = 0
    while n_done < n:
        m = min(batch, n - n_done)
        r = rng.random((m, 4))
        x, y, xp, yp = r[:, 0] * a, r[:, 1] * b, r[:, 2] * a, r[:, 3] * b
        d = np.sqrt((x - xp) ** 2 + (y - yp) ** 2)
        sums.append(1.0 / np.maximum(d, 1e-300))
        n_done += m
    vals = np.concatenate(sums)
    mean = vals.mean()
    se = vals.std(ddof=1) / math.sqrt(len(vals))
    return (a * b) ** 2 * mean, (a * b) ** 2 * se


# ---------------------------------------------------------------------------
# 3. finite-difference biharmonic eigenvalue (simply supported)
# ---------------------------------------------------------------------------
def dry_modes_fd(nx_idx=81, ny_idx=49):
    """lambda = m'' omega^2 / D are eigenvalues of C = -L L / h^2.

    phi = laplacian(w);  laplacian(phi) = -lambda w;  w = phi = 0 on boundary.
    Eliminating phi:  (L L / h^2) w = -lambda w  ->  C w = lambda w, C = -L L/h^2.
    Grid: (nx-1):(ny-1) = a:b with uniform h.
    """
    from scipy.sparse import diags, eye, kron
    from scipy.sparse.linalg import eigsh

    a, b = A_LEN, B_LEN
    nx, ny = nx_idx, ny_idx
    hx, hy = a / (nx - 1), b / (ny - 1)
    assert abs(hx - hy) / hx < 1e-9, "need uniform h"
    h = hx
    nxi, nyi = nx - 2, ny - 2
    e = np.ones(nxi)
    Tx = diags([e, -2 * e, e], [1, 0, -1], shape=(nxi, nxi))
    Ty = diags([e, -2 * e, e], [1, 0, -1], shape=(nyi, nyi))
    # x-major ordering: Lx = kron(Iy, Tx), Ly = kron(Ty, Ix)
    L = (kron(eye(nyi), Tx) + kron(Ty, eye(nxi))) / h ** 2
    # L negative definite -> C = L L positive definite; lambda = m'' w^2 / D
    C = L @ L
    C = (C + C.T) / 2.0
    vals, _ = eigsh(C, k=4, which="SM")
    vals = np.sort(vals)
    return np.sqrt(np.maximum(vals, 0.0) * D / M2), h


def main():
    out = {}

    i250 = i_rect_smooth2d(250)
    i400 = i_rect_smooth2d(400)
    i500 = i_rect_smooth2d(500)
    I_rect = i500
    out["I_rect_smooth2d_250"] = i250
    out["I_rect_smooth2d_400"] = i400
    out["I_rect_smooth2d_500"] = i500
    out["I_rect_smooth2d_spread"] = max(abs(i250 - i500), abs(i400 - i500))
    A_rect = RHO / (2 * math.pi) * I_rect
    out["A_rect_kg_smooth2d"] = A_rect
    out["I_rect_spec"] = SPEC["I_rect"]
    out["A_rect_spec_kg"] = SPEC["A_rect_kg"]
    out["I_rect_rel_diff"] = abs(I_rect - SPEC["I_rect"]) / SPEC["I_rect"]
    out["A_rect_rel_diff"] = abs(A_rect - SPEC["A_rect_kg"]) / SPEC["A_rect_kg"]

    I_mc, se_mc = i_rect_mc4d(2 ** 23)
    A_mc = RHO / (2 * math.pi) * I_mc
    out["I_rect_mc4d"] = I_mc
    out["I_rect_mc4d_se"] = se_mc
    out["A_rect_kg_mc4d"] = A_mc
    out["I_rect_mc4d_rel_diff"] = abs(I_mc - SPEC["I_rect"]) / SPEC["I_rect"]
    out["A_rect_mc4d_rel_diff"] = abs(A_mc - SPEC["A_rect_kg"]) / SPEC["A_rect_kg"]

    omegas_fd, h = dry_modes_fd()
    out["fd_h"] = h
    out["fd_omegas"] = omegas_fd.tolist()
    w11_closed = math.sqrt(D / M2) * ((1 * math.pi / A_LEN) ** 2 + (1 * math.pi / B_LEN) ** 2)
    w21_closed = math.sqrt(D / M2) * ((2 * math.pi / A_LEN) ** 2 + (1 * math.pi / B_LEN) ** 2)
    out["omega_11_closed"] = w11_closed
    out["omega_21_closed"] = w21_closed
    out["omega_11_spec"] = SPEC["omega_11"]
    out["omega_21_spec"] = SPEC["omega_21"]
    out["omega_11_closed_vs_spec"] = abs(w11_closed - SPEC["omega_11"]) / SPEC["omega_11"]
    out["omega_21_closed_vs_spec"] = abs(w21_closed - SPEC["omega_21"]) / SPEC["omega_21"]
    out["omega_11_fd_vs_closed"] = abs(omegas_fd[0] - w11_closed) / w11_closed
    out["omega_21_fd_vs_closed"] = abs(omegas_fd[1] - w21_closed) / w21_closed
    out["D_Nm"] = D
    out["mass_per_area_kg_m2"] = M2

    print(json.dumps(out, indent=2))
    with open("/tmp/m33688_independent_verify.json", "w") as f:
        json.dump(out, f, indent=2)
    print("written /tmp/m33688_independent_verify.json")


if __name__ == "__main__":
    main()
