#!/usr/bin/env python3
"""Independent verification of Mie series reference values for BEM-ACOUSTIC-SPHERE-SCATTERING."""
import numpy as np
from scipy.special import spherical_jn, spherical_yn

def mie_coeffs(k, a, n_terms):
    ka = k * a
    out = np.empty(n_terms, dtype=np.complex128)
    for n in range(n_terms):
        jn_d = spherical_jn(n, ka, derivative=True)
        hn_d = spherical_jn(n, ka, derivative=True) + 1j * spherical_yn(n, ka, derivative=True)
        out[n] = -jn_d / hn_d
    return out

def mie_potential(k, a, d, points, n_terms):
    x = np.asarray(points, dtype=float)
    r = np.linalg.norm(x, axis=1)
    cos_theta = np.clip((x @ d) / np.maximum(r, np.finfo(float).tiny), -1.0, 1.0)
    coeffs = mie_coeffs(k, a, n_terms)
    total = np.zeros(x.shape[0], dtype=np.complex128)
    for n, coeff in enumerate(coeffs):
        if abs(coeff) <= 1e-14:
            continue
        jn = spherical_jn(n, k * r)
        yn = spherical_yn(n, k * r)
        hn = jn + 1j * yn
        # Legendre polynomial P_n(cos_theta)
        # Using numpy.polynomial.legendre.legval with coefficients [0,..,0,1]
        from numpy.polynomial.legendre import legval
        P_n = legval(cos_theta, [0.0] * n + [1.0])
        total += (2 * n + 1) * (1j ** n) * coeff * hn * P_n
    return total

# Parameters
a = 0.1  # m
c = 1500.0  # m/s
omega = 100.0  # rad/s
k = omega / c
n_terms = 20
d = np.array([1.0, 0.0, 0.0])

# Observation points
obs_radii = [0.2, 0.5, 1.0]
obs_angles = [0, 45, 90, 135, 180]
points = []
for r in obs_radii:
    for th_deg in obs_angles:
        th = np.radians(th_deg)
        points.append(np.array([r * np.sin(th), 0.0, r * np.cos(th)]))
points = np.array(points)

# Calculate reference
ref_norm = np.abs(mie_potential(k, a, d, points, n_terms))

# Calculate sigma_scat
coeffs = mie_coeffs(k, a, n_terms)
sigma_mie = (4.0 * np.pi / k**2) * np.sum((2.0 * np.arange(n_terms) + 1.0) * np.abs(coeffs)**2)

# Print results
print("Independent Mie Reference Values:")
for i, r in enumerate(obs_radii):
    for j, th in enumerate(obs_angles):
        idx = i * len(obs_angles) + j
        print(f"r={r}_theta={th}deg: {ref_norm[idx]:.10e}")
print(f"sigma_scat: {sigma_mie:.10e} m^2")

# Compare with previous verdict.json values
prev_ref = {
    "r=0.2_theta=0deg": 6.789972942337887e-06,
    "r=0.2_theta=45deg": 0.0005892519272480991,
    "r=0.2_theta=90deg": 0.0008333423423071298,
    "r=0.2_theta=135deg": 0.0005892519272480992,
    "r=0.2_theta=180deg": 6.789972942337885e-06,
    "r=0.5_theta=0deg": 2.9233930569117217e-06,
    "r=0.5_theta=45deg": 9.428044173814369e-05,
    "r=0.5_theta=90deg": 0.00013334156591207104,
    "r=0.5_theta=135deg": 9.42804417381437e-05,
    "r=0.5_theta=180deg": 2.9233930569117213e-06,
    "r=1_theta=0deg": 1.476511101067969e-06,
    "r=1_theta=45deg": 2.357023870935258e-05,
    "r=1_theta=90deg": 3.334155949421732e-05,
    "r=1_theta=135deg": 2.3570238709352584e-05,
    "r=1_theta=180deg": 1.4765111010679686e-06
}
prev_sigma = 4.8263872854707506e-11

print("\nComparison with previous verdict.json:")
max_diff = 0
for i, r in enumerate(obs_radii):
    for j, th in enumerate(obs_angles):
        idx = i * len(obs_angles) + j
        lab = f"r={r}_theta={th}deg"
        diff = abs(ref_norm[idx] - prev_ref[lab])
        max_diff = max(max_diff, diff)
        if diff > 1e-15:
            print(f"  {lab}: new={ref_norm[idx]:.10e}, prev={prev_ref[lab]:.10e}, diff={diff:.2e}")
print(f"  sigma: new={sigma_mie:.10e}, prev={prev_sigma:.10e}, diff={abs(sigma_mie - prev_sigma):.2e}")
print(f"  Max absolute diff: {max_diff:.2e}")
