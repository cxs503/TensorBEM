"""
Calculate reference added mass coefficients for a 2D cylinder near a free surface.
Based on Lamb (1932) Sec 6.10.
The series expansion is:
mu_11 = 1 - 2 * sum_{n=1}^{inf} (a/h)^{2n} * n/(n+1)
"""
import numpy as np

def added_mass_coefficient(h_over_a, n_terms=100000):
    """
    Calculate the added mass coefficient mu_11 for a cylinder near a free surface.
    
    Parameters:
    h_over_a: Depth-to-radius ratio (h/a)
    n_terms: Number of terms in the series expansion
    
    Returns:
    mu_11: Dimensionless added mass coefficient
    """
    a_h = 1.0 / h_over_a
    mu_11 = 1.0
    for n in range(1, n_terms + 1):
        term = (a_h ** (2 * n)) * (n / (n + 1))
        mu_11 -= 2 * term
    return mu_11

# Calculate reference values for h/a = 1.5, 2.0, 3.0, 5.0
h_over_a_values = [1.5, 2.0, 3.0, 5.0]
ref_values = {}
for h_over_a in h_over_a_values:
    mu_11 = added_mass_coefficient(h_over_a, n_terms=100000)
    ref_values[h_over_a] = mu_11
    print(f"h/a = {h_over_a}: mu_11 = {mu_11:.6f}")

# Save reference values to a JSON file
import json
with open('/root/tp-agent/work/m32984/ref_values.json', 'w') as f:
    json.dump(ref_values, f, indent=2)
print("Reference values saved to /root/tp-agent/work/m32984/ref_values.json")
