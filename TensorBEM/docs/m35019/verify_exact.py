#!/usr/bin/env python3
"""Independent verification of the exact rigid-cylinder point-source solution.

Two disjoint routes:
  A) Fourier-BC: directly evaluate dp_I/dr of (i/4)H0^(1)(k|r-rs|) on r=a,
     trapezoidal FFT, scattered coeff C_n = -[dp_I/dr]_n / (k H_n^(1)'(ka)).
  B) Hankel series with the CORRECT 2-D addition theorem
     H0^(1)(k|r-rs|) = sum_n J_n(k r_<) H_n^(1)(k r_>) e^{in th}
     (NO i^n phase when summing all integers n) and rigid-BC coeff
     A_n = -(i/4) H_n^(1)(kd) J_n'(ka) / (k H_n^(1)'(ka)).

Also evaluates the BUGGY case.json formula to confirm it produces the wrong refs.
"""
import numpy as np
from scipy.special import jv, yv, jvp, yvp

def H1(n, z):
    return jv(n, z) + 1j * yv(n, z)

def H1p(n, z):
    return jvp(n, z) + 1j * yvp(n, z)

k, a, d = 1.0, 1.0, 3.0
r_far = 10.0
thetas = [0.0, np.pi/2, np.pi]

# ---- Route A: Fourier-BC (direct incident derivative, no addition theorem) ----
n_theta = 8192
theta_g = 2*np.pi*np.arange(n_theta)/n_theta
R = np.sqrt(a*a + d*d - 2*a*d*np.cos(theta_g))
dpi_dr = -0.25j * k * H1(1, k*R) * (a - d*np.cos(theta_g)) / R
fourier = np.fft.fft(dpi_dr) / n_theta

def exact_A(theta, n_max=80):
    x, y = r_far*np.cos(theta), r_far*np.sin(theta)
    p_I = 0.25j * H1(0, k*np.hypot(x-d, y))
    p_S = 0.0j
    for n in range(-n_max, n_max+1):
        Cn = -fourier[n % n_theta] / (k * H1p(n, k*a))
        p_S += Cn * H1(n, k*r_far) * np.exp(1j*n*theta)
    return p_I + p_S

# ---- Route B: Hankel series with correct addition theorem ----
def exact_B(theta, n_max=80):
    p_I = 0.0j
    p_S = 0.0j
    for n in range(-n_max, n_max+1):
        p_I += 0.25j * jv(n, k*d) * H1(n, k*r_far) * np.exp(1j*n*theta)
        An = -0.25j * jvp(n, k*a) * H1(n, k*d) / (k * H1p(n, k*a))
        p_S += An * H1(n, k*r_far) * np.exp(1j*n*theta)
    return p_I + p_S

# ---- Buggy case.json formula (for confirmation) ----
def buggy_formula(theta, n_max=80):
    p = 0.0j
    for n in range(-n_max, n_max+1):
        Bn = -jvp(n, k*a) / H1p(n, k*a)
        p += 0.25j * (1j**n) * jv(n, k*d) * (1 + Bn) * H1(n, k*r_far) * np.exp(1j*n*theta)
    return p

print(f"{'theta':>10} | {'Route A':>12} | {'Route B':>12} | {'Buggy':>12} | {'case.json':>12}")
print("-" * 75)
case_refs = {0.0: 0.08909877, np.pi/2: 0.05961438, np.pi: 0.06134911}
for th in thetas:
    pA = exact_A(th)
    pB = exact_B(th)
    pBuggy = buggy_formula(th)
    ref = case_refs[th]
    print(f"{np.degrees(th):>8.1f} | {abs(pA):>12.8f} | {abs(pB):>12.8f} | {abs(pBuggy):>12.8f} | {ref:>12.8f}")
    print(f"{'':>10} | A-B diff: {abs(pA-pB):.2e}  | buggy vs case: {abs(abs(pBuggy)-ref):.2e}")

print("\nComplex values (Route A):")
for th in thetas:
    pA = exact_A(th)
    print(f"  theta={np.degrees(th):.1f}: {pA.real:.6e} {pA.imag:+.6e}j  |p|={abs(pA):.8f}")
