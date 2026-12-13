#!/usr/bin/env python3
"""R2 (m31857) fully independent verification of BEM-CRACK-SIF-CENTRE.

Independence statement
----------------------
This script does NOT reuse the repo solver's Chebyshev route.  It
re-implements the hypersingular basis action I_n(s) from scratch using
singularity stripping + Gauss-Legendre finite-part quadrature (no closed
forms from the repo), assembles the collocation matrix itself, solves it,
and extracts K_I.  It then compares against (a) the Tada closed form and
(b) the repo's own ``chebyshev_basis_action`` closed form, to detect any
circularity or hard-coding in the primary route.

Formulation (re-derived independently from the module docstring):
    sigma = -E'/(4 pi) * FP int_{-a}^{a} D(xi)/(x-xi)^2 dxi
    D(xi) = sqrt(a^2-xi^2) * sum_n c_n T_n(xi/a)
    I_n(s) = FP int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi)^2 dxi
    collocation: sum_n c_n I_n(s_j) = -4 pi sigma / E'   (s_j = roots of T_N)
    K_I = E' * c_0 * sqrt(pi a) / 4
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# ---------------------------------------------------------------------------
# 1. Independent reference (Tada Eq. 2.1a, centre crack, F(0)=1)
# ---------------------------------------------------------------------------
CASE = json.loads((pathlib.Path(__file__).parent / "case.json").read_text())
P = CASE["params"]
sigma = P["sigma_MPa"] * 1e6
a = P["a_mm"] * 1e-3
E = P["E_GPa"] * 1e9
nu = P["nu"]
e_prime = E / (1.0 - nu ** 2)
ref_case = CASE["ref"][0]["value"]
ref_indep = sigma * math.sqrt(math.pi * a)
print(f"[1] ref (case.json)   = {ref_case!r}")
print(f"[1] ref (independent) = {ref_indep!r}")
print(f"[1] ref match         = {ref_case == ref_indep}  "
      f"(rel {abs(ref_case-ref_indep)/ref_indep:.3e})")

# ---------------------------------------------------------------------------
# 2. My own numerical quadrature for I_n(s) (Hadamard finite part)
# ---------------------------------------------------------------------------
NGL = 400
x_gl, w_gl = np.polynomial.legendre.leggauss(NGL)
HD = 1e-5  # central-difference step for f', f''


def _cheb(n: int, t: np.ndarray) -> np.ndarray:
    return np.cos(n * np.arccos(np.clip(t, -1.0, 1.0)))


def _f(n: int, xi):
    return np.sqrt(np.clip(1.0 - np.asarray(xi, float) ** 2, 0.0, None)) * _cheb(n, np.asarray(xi, float))


def my_I(n: int, s: float) -> float:
    """FP int_{-1}^{1} sqrt(1-xi^2) T_n(xi) / (s-xi)^2 dxi  (my own)."""
    fs = float(_f(n, s))
    fp = (_f(n, s + HD) - _f(n, s - HD)) / (2 * HD)
    fpp = (_f(n, s + HD) - 2 * fs + _f(n, s - HD)) / HD ** 2
    xi = x_gl
    num = _f(n, xi) - fs - fp * (xi - s)
    phi = np.where(np.abs(xi - s) > 1e-12, num / (xi - s) ** 2, 0.5 * fpp)
    term_fp = fs * 2.0 / (s ** 2 - 1.0)
    term_fp1 = fp * math.log(abs((s - 1.0) / (s + 1.0)))
    term_reg = float(np.sum(w_gl * phi))
    return term_fp + term_fp1 + term_reg


# ---------------------------------------------------------------------------
# 3. Compare my quadrature against the repo closed form (chebyshev_basis_action)
# ---------------------------------------------------------------------------
from tensorbem.crack_sif import chebyshev_basis_action  # noqa: E402

N = 12
s_test = np.cos((2 * np.arange(N) + 1) * np.pi / (2 * N))
max_rel_I = 0.0
worst = (0, 0.0, 0.0)
for n in range(N):
    for j, s in enumerate(s_test):
        mine = my_I(n, float(s))
        repo = chebyshev_basis_action(float(s), N)[n]
        scale = max(1e-30, abs(repo))
        rel = abs(mine - repo) / scale
        if rel > max_rel_I:
            max_rel_I = rel
            worst = (n, float(s), rel)
print(f"[3] max |I_mine - I_repo|/|I_repo| over n<={N-1}, {N} collocation pts "
      f"= {max_rel_I:.3e}  (worst n={worst[0]}, s={worst[1]:.4f})")

# ---------------------------------------------------------------------------
# 4. Fully independent end-to-end: my matrix, my solve, my K_I
# ---------------------------------------------------------------------------
def my_solve(n_terms: int) -> tuple[float, float]:
    s = np.cos((2 * np.arange(n_terms) + 1) * np.pi / (2 * n_terms))
    A = np.zeros((n_terms, n_terms))
    for j in range(n_terms):
        for n in range(n_terms):
            A[j, n] = my_I(n, float(s[j]))
    b = -4.0 * math.pi * sigma / e_prime * np.ones(n_terms)
    c = np.linalg.solve(A, b)
    k = e_prime * c[0] * math.sqrt(math.pi * a) / 4.0
    return k, float(np.linalg.cond(A))


print("[4] fully independent end-to-end (my quadrature, my matrix, my solve):")
for n_terms in (1, 4, 8, 16):
    k_mine, cond = my_solve(n_terms)
    rel = abs(k_mine - ref_indep) / ref_indep
    print(f"    n_terms={n_terms:2d}: K_mine={k_mine:.6f}  "
          f"rel_vs_Tada={rel:.3e}  cond={cond:.3f}")

# ---------------------------------------------------------------------------
# 5. Cross-check: repo constant-DD route (independent numerical BIE solve)
# ---------------------------------------------------------------------------
from tensorbem.crack_sif import solve_crack_sif  # noqa: E402

print("[5] repo constant-DD route (independent numerical BIE solve):")
for n_el in (40, 80, 160):
    r = solve_crack_sif(sigma, a, E, nu, n_el, method="constant")
    rel = abs(r.sif_got - ref_indep) / ref_indep
    print(f"    n={n_el:3d}: K={r.sif_got:.6f}  rel_vs_Tada={rel:.4f} "
          f"({'<2%' if rel <= 0.02 else '>=2%'})")

# ---------------------------------------------------------------------------
# 6. Perturbation probe: does the repo Chebyshev route track the physics for
#    ARBITRARY parameters (would fail if c_0 were hard-coded to 4*sigma/E')?
# ---------------------------------------------------------------------------
print("[6] perturbation probe (arbitrary sigma, a, E, nu):")
for (sg, ag, Eg, nug) in [(123.456e6, 0.017, 200e9, 0.3),
                          (55.0e6, 0.031, 70e9, 0.25),
                          (250.0e6, 0.005, 110e9, 0.33)]:
    r = solve_crack_sif(sg, ag, Eg, nug, 10, method="chebyshev")
    k_ref = sg * math.sqrt(math.pi * ag)
    rel = abs(r.sif_got - k_ref) / k_ref
    print(f"    sigma={sg:.3e} a={ag} E={Eg:.3e} nu={nug}: "
          f"K_got={r.sif_got:.6f} K_ref={k_ref:.6f} rel={rel:.3e}")

print("\nDONE")
