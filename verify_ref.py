#!/usr/bin/env python3
"""Verify reference values for BEM-TWO-SPHERE-CAPACITANCE."""

import math

# Parameters
a = 1.0  # radius
d = 3.0  # centre separation
alpha = math.acosh(d / (2 * a))
print(f"alpha = {alpha}")

# Bispherical series
# C11/eps0 = 4*pi*a*sinh(alpha)*sum_{n>=1} 1/sinh((2n-1)*alpha)
# C12/eps0 = -4*pi*a*sinh(alpha)*sum_{n>=1} 1/sinh(2n*alpha)

sinh_alpha = math.sinh(alpha)
sum_odd = 0.0
sum_even = 0.0
for n in range(1, 100):
    sum_odd += 1.0 / math.sinh((2 * n - 1) * alpha)
    sum_even += 1.0 / math.sinh(2 * n * alpha)

C11_eps0 = 4 * math.pi * a * sinh_alpha * sum_odd
C12_eps0 = -4 * math.pi * a * sinh_alpha * sum_even

print(f"C11/eps0 = {C11_eps0}")
print(f"C12/eps0 = {C12_eps0}")

# Common mode: V1=V2=1
# Q1 = (C11+C12)*1 + (C12+C11)*1 = 2*(C11+C12)
# Q2 = (C12+C11)*1 + (C11+C12)*1 = 2*(C11+C12)
# Total charge Q_tot = Q1 + Q2 = 4*(C11+C12)
# Pair capacitance C_pair = Q_tot / (2*V) = 2*(C11+C12)
C_pair_eps0 = 2 * (C11_eps0 + C12_eps0)
print(f"C_pair/eps0 (common mode) = {C_pair_eps0}")

# Differential mode: V1=1, V2=-1
# Q1 = (C11-C12)*1 + (C12-C11)*(-1) = 2*(C11-C12)
# Q2 = (C12-C11)*1 + (C11-C12)*(-1) = 2*(C12-C11) = -Q1
# Charge magnitude on +1V sphere: |Q1| = 2*(C11-C12)
Q1_diff_eps0 = 2 * (C11_eps0 - C12_eps0)
print(f"Q1/eps0 (differential mode) = {Q1_diff_eps0}")

# Isolated sphere capacitance: C_iso = 4*pi*a
C_iso_eps0 = 4 * math.pi * a
print(f"C_iso/eps0 = {C_iso_eps0}")

# Interference ratio: C_pair / (2*C_iso)
interference_ratio = C_pair_eps0 / (2 * C_iso_eps0)
print(f"Interference ratio = {interference_ratio}")

# Expected values from prompt
print("\n--- Expected from prompt ---")
print(f"C_pair/eps0 = 19.030621615284705")
print(f"Interference ratio = 0.7572043750460077")
print(f"Q1/eps0 (diff) = 19.294034844393586")
