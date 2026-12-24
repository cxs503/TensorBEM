#!/usr/bin/env python3
"""CORRECT exact solution for BEM-2D-ACOUSTIC-POINT-SRC (re-reviewer m35030).

Uses the VERIFIED 2-D addition theorem (NO i^n):
  H0(k|r-r'|) = sum_n J_n(k r_<) H_n^(1)(k r_>) e^{in(th-th')}
Rigid-BC scattered coefficient (no spurious 1/k):
  C_n = -(i/4) J_n'(ka) H_n^(1)(kd) / H_n^(1)'(ka)
Total field (valid r>a): p_tot = p_I(exact) + sum_n C_n H_n^(1)(kr) e^{in th}
Cross-check: fully-expanded r>d form and Fourier-BC (FFT) route.
"""
import numpy as np
from scipy.special import jv, yv, jvp, yvp

def _s(n): return 1.0 if (n % 2 == 0) else -1.0
def J(n, z):  return _s(n)*jv(abs(n), z)
def H1(n, z): return _s(n)*(jv(abs(n), z) + 1j*yv(abs(n), z))
def Jp(n, z): return _s(n)*jvp(abs(n), z)
def H1p(n, z): return _s(n)*(jvp(abs(n), z) + 1j*yvp(abs(n), z))

a, ka, d = 1.0, 1.0, 3.0
k = ka/a
r = 10.0*a
thetas = [0.0, np.pi/2, np.pi]
N = 60

def pI_exact(x, y):
    return 0.25j*H1(0, k*np.hypot(x-d, y))

# CORRECT scattered coefficients (no i^n, no 1/k)
Cn = {n: -(0.25j)*Jp(n, k*a)*H1(n, k*d)/H1p(n, k*a) for n in range(-N, N+1)}

def pS(th):
    return sum(Cn[n]*H1(n, k*r)*np.exp(1j*n*th) for n in range(-N, N+1))

print("=== CORRECT: exact incident + scattered (C_n no i^n, no 1/k) ===")
res = {}
for th in thetas:
    x, y = r*np.cos(th), r*np.sin(th)
    ptot = pI_exact(x, y) + pS(th)
    res[th] = abs(ptot)
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print("=== cross-check: fully-expanded r>d: (i/4)sum [J_n(kd)-J_n'(ka)H_n(kd)/H_n'(ka)] H_n(kr) e^{in th} ===")
for th in thetas:
    s = sum((J(n, k*d) - Jp(n, k*a)*H1(n, k*d)/H1p(n, k*a))*H1(n, k*r)*np.exp(1j*n*th)
            for n in range(-N, N+1))
    ptot = 0.25j*s
    print(f"  theta={np.degrees(th):6.1f}  |p_tot|={abs(ptot):.8e}")

print("=== cross-check: Fourier-BC (FFT, no addition theorem) ===")
n_theta = 8192
th_g = 2*np.pi*np.arange(n_theta)/n_theta
R = np.sqrt(a*a + d*d - 2*a*d*np.cos(th_g))
dpi_dr = -0.25j*k*H1(1, k*R)*(a - d*np.cos(th_g))/R
fourier = np.fft.fft(dpi_dr)/n_theta
for th in thetas:
    x, y = r*np.cos(th), r*np.sin(th)
    pI = pI_exact(x, y)
    pS = sum(-fourier[n % n_theta]/H1p(n, k*a)*H1(n, k*r)*np.exp(1j*n*th) for n in range(-N, N+1))
    ptot = pI + pS
    print(f"  theta={np.degrees(th):6.1f}  |p_tot|={abs(ptot):.8e}")

print()
print("=== COMPARISON ===")
orig = {0.0:0.08909877, np.pi/2:0.05961438, np.pi:0.06134911}
corr = {0.0:0.05306764, np.pi/2:0.07750207, np.pi:0.05119262}
print(f"{'theta':>8} {'CORRECT':>12} {'orig_spec':>12} {'corr_case':>12} {'err_orig':>10} {'err_corr':>10}")
for th in thetas:
    c = res[th]
    print(f"{np.degrees(th):7.1f} {c:12.8f} {orig[th]:12.8f} {corr[th]:12.8f} "
          f"{abs(c-orig[th])/orig[th]:10.2e} {abs(c-corr[th])/corr[th]:10.2e}")
