"""INDEPENDENT reference verification for BEM-2D-ACOUSTIC-CYL (m30443 review).

Rigid (Neumann) cylinder, plane wave incident along +x, ka=1, a=0.1, k=10.
Scattered field p_s must satisfy:
  (1) Helmholtz, outgoing (Hankel H^(1))
  (2) Neumann on r=a:  d p_s/dr = - d p_i/dr   (rigid wall, total normal deriv = 0)

General outgoing field:  p_s = sum_{n=-inf}^{inf} B_n H_n(kr) e^{i n theta}
Incident:                p_i = sum_{n=-inf}^{inf} i^n J_n(kr) e^{i n theta}
Neumann =>  B_n H_n'(ka) = - i^n J_n'(ka)  =>  B_n = A_n = -i^n J_n'(ka)/H_n'(ka)
Symmetry:  A_{-n} = A_n  (since J_{-n}=(-1)^n J_n, H_{-n}=(-1)^n H_n)
=>  p_s = A_0 H_0 + 2 sum_{n>=1} A_n H_n cos(n theta)   [FULL/EVEN expansion]

The SPEC's one-sided sum  sum_{n=0}^{N} A_n H_n e^{i n theta}  is a DIFFERENT
quantity. We compute both and test the Neumann condition numerically.
"""
import numpy as np
from scipy.special import jv, jvp, yv, yvp

a = 0.1
ka = 1.0
k = ka / a          # 10 rad/m
r = 10.0 * a        # 1.0 m  (r = 10a)
N = 60

def A(n):
    Jp = jvp(n, ka)
    Hp = jvp(n, ka) + 1j * yvp(n, ka)
    return (-1j**n) * Jp / Hp

def H(n, kr):
    return jv(n, kr) + 1j * yv(n, kr)

def full_even(theta):
    """A_0 H_0 + 2 sum_{n>=1} A_n H_n cos(n theta)"""
    s = A(0) * H(0, k * r)
    for n in range(1, N):
        s += 2.0 * A(n) * H(n, k * r) * np.cos(n * theta)
    return s

def one_sided(theta):
    """sum_{n=0}^{N} A_n H_n e^{i n theta}  (the SPEC's series)"""
    s = 0.0 + 0.0j
    for n in range(0, N):
        s += A(n) * H(n, k * r) * np.exp(1j * n * theta)
    return s

def neumann_residual_full(theta):
    """Check d p_s/dr + d p_i/dr at r=a for the FULL expansion (should be ~0)."""
    # d p_s/dr = sum_{n=-inf}^{inf} A_n H_n'(ka) e^{i n theta}
    #          = A_0 H_0' + 2 sum_{n>=1} A_n H_n' cos(n theta)
    dps = A(0) * (jvp(0, ka) + 1j * yvp(0, ka))
    for n in range(1, N):
        dps += 2.0 * A(n) * (jvp(n, ka) + 1j * yvp(n, ka)) * np.cos(n * theta)
    # d p_i/dr = sum i^n J_n'(ka) e^{i n theta} = J_0' + 2 sum i^n J_n' cos(n theta)
    dpi = jvp(0, ka)
    for n in range(1, N):
        dpi += 2.0 * (1j**n) * jvp(n, ka) * np.cos(n * theta)
    return dps + dpi

def neumann_residual_onesided(theta):
    """Check d p_s/dr + d p_i/dr at r=a for the ONE-SIDED sum (should be ~0 if valid)."""
    # one-sided p_s = sum_{n=0}^{N} A_n H_n e^{i n theta}
    # d p_s/dr = sum_{n=0}^{N} A_n H_n'(ka) e^{i n theta}
    dps = 0.0 + 0.0j
    for n in range(0, N):
        dps += A(n) * (jvp(n, ka) + 1j * yvp(n, ka)) * np.exp(1j * n * theta)
    dpi = jvp(0, ka)
    for n in range(1, N):
        dpi += 2.0 * (1j**n) * jvp(n, ka) * np.cos(n * theta)
    return dps + dpi

print("=" * 70)
print("INDEPENDENT REFERENCE VERIFICATION  (ka=1, r=10a, a=0.1, k=10)")
print("=" * 70)
for label, theta in [("theta=0", 0.0), ("theta=pi/2", np.pi / 2), ("theta=pi", np.pi)]:
    f = full_even(theta)
    o = one_sided(theta)
    print(f"\n{label}:")
    print(f"  FULL/EVEN  p_s = {f.real:.6e} {f.imag:+.6e}j   |p_s| = {abs(f):.7f}")
    print(f"  ONE-SIDED  p_s = {o.real:.6e} {o.imag:+.6e}j   |p_s| = {abs(o):.7f}")
    print(f"  Neumann residual FULL      = {abs(neumann_residual_full(theta)):.3e}")
    print(f"  Neumann residual ONE-SIDED = {abs(neumann_residual_onesided(theta)):.3e}")

print("\n" + "=" * 70)
print("SPEC values (one-sided):  [0.1023056, 0.2117212, 0.1724275]")
print("m30418 values (full/even): [0.1733359, 0.1563260, 0.2313584]")
print("=" * 70)
