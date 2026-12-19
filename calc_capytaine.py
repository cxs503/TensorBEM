"""
Calculate added mass for a 2D cylinder near a free surface using capytaine.
"""
import numpy as np
import capytaine as cpt
import pandas as pd

# Define the cylinder
radius = 1.0
depths = [1.5, 2.0, 3.0, 5.0]

# Define the frequency
omega = 0.0

# Define the mesh resolution
n_panels = 64

# Create a list to store results
results = []

for h in depths:
    # Create the cylinder
    cylinder = cpt.Cylinder(
        length=1.0,  # Unit length
        radius=radius,
        center=(0, -h),
        n_panels=n_panels,
    )
    
    # Create the simulation
    simulation = cpt.BEMSolver()
    
    # Calculate the added mass
    added_mass = simulation.added_mass(cylinder, omega, mode=1)  # Mode 1 is surge
    
    # Calculate the dimensionless added mass coefficient
    mu_11 = added_mass / (np.pi * 1025.0 * radius**2)
    
    results.append({
        'h': h,
        'h_over_a': h / radius,
        'added_mass': added_mass,
        'mu_11': mu_11,
    })
    
    print(f"h = {h}: mu_11 = {mu_11:.6f}")

# Save results to a JSON file
import json
with open('/root/tp-agent/work/m32984/capytaine_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to /root/tp-agent/work/m32984/capytaine_results.json")
