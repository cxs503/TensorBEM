#!/usr/bin/env python3
"""Definitive test of the 2-D addition theorem form.

Test: does H0(k|r-r'|) = sum_n i^n J_n(k r_<) H_n(k r_>) e^{in(th-th')}  (Form A)
      or  H0(k|r-r'|) = sum_n     J_n(k r_<) H_n(k r_>) e^{in(th-th')}  (Form B)?
Compare each against the DIRECT scipy H0 evaluation (ground truth).
"""
import numpy as np
from scipy.special import jv, yv

def H1(n, z):
    s = 1.0 if (n % 2 == 0) else -1.0
    return s*(jv(abs(n), z) + 1j*yv(abs(n), z))
def J(n, z):
    s = 1.0 if (n % 2 == 0) else -1.0
    return s*jv(abs(n), z)

k = 1.0
N = 60
tests = [
    (1.0, 3.0, 0.5, 0.2),
    (2.0, 3.0, 1.1, 0.0),
    (0.5, 3.0, 2.0, 0.7),
    (3.5, 2.0, 0.3, 1.5),   # r > r'
]
for (r, rp, th, thp) in tests:
    x, y = r*np.cos(th), r*np.sin(th)
    xp, yp = rp*np.cos(thp), rp*np.sin(thp)
    R = np.hypot(x-xp, y-yp)
    lhs = H1(0, k*R)
    rlt, rgt = min(r,rp), max(r,rp)
    dth = th - thp
    sA = 0.0j; sB = 0.0j
    for n in range(-N, N+1):
        base = J(n, k*rlt)*H1(n, k*rgt)*np.exp(1j*n*dth)
        sA += (1j**n)*base
        sB += base
    print(f"r={r} rp={rp} th={th} thp={thp}")
    print(f"  LHS(direct) = {lhs:.8e}")
    print(f"  Form A (i^n) = {sA:.8e}   relerr={abs(sA-lhs)/abs(lhs):.2e}")
    print(f"  Form B (no i^n) = {sB:.8e}   relerr={abs(sB-lhs)/abs(lhs):.2e}")
