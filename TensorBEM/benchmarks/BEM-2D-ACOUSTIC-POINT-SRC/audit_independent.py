#!/usr/bin/env python3
"""INDEPENDENT exact-solution check for BEM-2D-ACOUSTIC-POINT-SRC.

Written from scratch by the re-reviewer (m35030). Does NOT import any
TensorBEM code. Computes |p_tot| at (r=10a, theta in {0, pi/2, pi}) for a
rigid (Neumann) cylinder radius a=1, point source at (d,0), d=3, ka=1.

Negative Bessel orders handled via J_{-n}=(-1)^n J_n (and same for Y, H, and
their z-derivatives), since scipy jvp/yvp are NaN for negative integer order.
"""
import numpy as np
from scipy.special import jv, yv, jvp, yvp

def _sgn(n):
    return 1.0 if (n % 2 == 0) else -1.0

def J(n, z):  return _sgn(n)*jv(abs(n), z)
def Y(n, z):  return _sgn(n)*yv(abs(n), z)
def H1(n, z): return _sgn(n)*(jv(abs(n), z) + 1j*yv(abs(n), z))
def Jp(n, z): return _sgn(n)*jvp(abs(n), z)
def H1p(n, z): return _sgn(n)*(jvp(abs(n), z) + 1j*yvp(abs(n), z))

a, ka, d = 1.0, 1.0, 3.0
k = ka/a
r = 10.0*a
thetas = [0.0, np.pi/2, np.pi]
N = 60

def pI_exact(x, y):
    R = np.hypot(x-d, y)
    return 0.25j*H1(0, k*R)

# scattered coefficients from rigid BC (addition theorem, r<d):
# C_n = -(i/4) i^n J_n'(ka) H_n^(1)(kd) / H_n^(1)'(ka)
Cn = {}
for n in range(-N, N+1):
    Cn[n] = -(0.25j)*(1j**n)*Jp(n, k*a)*H1(n, k*d)/H1p(n, k*a)

def pS(th):
    s = 0.0j
    for n in range(-N, N+1):
        s += Cn[n]*H1(n, k*r)*np.exp(1j*n*th)
    return s

print("=== M1: exact incident + scattered (coeffs via addition thm, r<d) ===")
for th in thetas:
    x, y = r*np.cos(th), r*np.sin(th)
    ptot = pI_exact(x, y) + pS(th)
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print("=== M2: fully-expanded r>d: (i/4)sum i^n[J_n(kd)-J_n'(ka)H_n(kd)/H_n'(ka)]H_n(kr)e^{in th} ===")
for th in thetas:
    s = 0.0j
    for n in range(-N, N+1):
        coeff = (1j**n)*(J(n, k*d) - Jp(n, k*a)*H1(n, k*d)/H1p(n, k*a))
        s += coeff*H1(n, k*r)*np.exp(1j*n*th)
    ptot = 0.25j*s
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print("=== M3: case.json corrected: (i/4)sum J_n(kd)[1-J_n'(ka)H_n(kd)/(k H_n'(ka))]H_n(kr)e^{in th} ===")
for th in thetas:
    s = 0.0j
    for n in range(-N, N+1):
        coeff = J(n, k*d)*(1.0 - Jp(n, k*a)*H1(n, k*d)/(k*H1p(n, k*a)))
        s += coeff*H1(n, k*r)*np.exp(1j*n*th)
    ptot = 0.25j*s
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print("=== M4: ORIGINAL spec: exact incident + (i/4)sum i^n J_n(kd) B_n H_n(kr) e^{in th}, B_n=-J_n'(ka)/H_n'(ka) ===")
for th in thetas:
    x, y = r*np.cos(th), r*np.sin(th)
    pI = pI_exact(x, y)
    s = 0.0j
    for n in range(-N, N+1):
        Bn = -Jp(n, k*a)/H1p(n, k*a)
        s += (1j**n)*J(n, k*d)*Bn*H1(n, k*r)*np.exp(1j*n*th)
    ptot = pI + 0.25j*s
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print("=== M5: Fourier-BC (FFT of direct incident normal derivative, NO addition theorem) ===")
n_theta = 8192
th_g = 2*np.pi*np.arange(n_theta)/n_theta
R = np.sqrt(a*a + d*d - 2*a*d*np.cos(th_g))
dpi_dr = -0.25j*k*H1(1, k*R)*(a - d*np.cos(th_g))/R
fourier = np.fft.fft(dpi_dr)/n_theta
for th in thetas:
    x, y = r*np.cos(th), r*np.sin(th)
    pI = pI_exact(x, y)
    pS = 0.0j
    for n in range(-N, N+1):
        Cn5 = -fourier[n % n_theta]/(k*H1p(n, k*a))
        pS += Cn5*H1(n, k*r)*np.exp(1j*n*th)
    ptot = pI + pS
    print(f"  theta={np.degrees(th):6.1f}  p_tot={ptot:.8e}  |p_tot|={abs(ptot):.8e}")

print()
print("=== Reference values to compare ===")
print("  ORIGINAL spec (task):  th0=0.08909877  th90=0.05961438  th180=0.06134911")
print("  case.json corrected:   th0=0.05306764  th90=0.07750207  th180=0.05119262")
