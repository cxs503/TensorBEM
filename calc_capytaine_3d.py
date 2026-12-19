"""
Calculate added mass for a 2D cylinder near a free surface using capytaine (3D approximation).
"""
import numpy as np
import capytaine as cpt
import pandas as pd

# Define the cylinder
radius = 1.0
length = 0.01  # Very small length to approximate 2D
depths = [1.5, 2.0, 3.0, 5.0]

# Define the frequency
omega = 0.0

# Define the mesh resolution
n_panels_theta = 64
n_panels_z = 1

# Create a list to store results
results = []

for h in depths:
    # Create the cylinder
    mesh = cpt.mesh_vertical_cylinder(
        length=length,
        radius=radius,
        center=(0, 0, -h),
        resolution=(1, n_panels_theta, n_panels_z),
    )
    
    # Create the floating body with rigid body DOFs
    body = cpt.FloatingBody(mesh, name=f"cylinder_h_{h}", dofs=cpt.rigid_body_dofs(only=["Surge"]))
    
    # Create the simulation
    simulation = cpt.BEMSolver()
    
    # Create the problem
    problem = cpt.RadiationProblem(body=body, omega=omega, radiating_dof="Surge")
    
    # Solve the problem
    result = simulation.solve(problem)
    
    # Calculate the added mass
    added_mass = result.added_mass["Surge"]
    
    # Calculate the added mass per unit length
    added_mass_per_unit_length = added_mass / length
    
    # Calculate the dimensionless added mass coefficient
    mu_11 = added_mass_per_unit_length / (np.pi * 1025.0 * radius**2)
    
    results.append({
        'h': h,
        'h_over_a': h / radius,
        'added_mass_per_unit_length': added_mass_per_unit_length,
        'mu_11': mu_11,
    })
    
    print(f"h = {h}: mu_11 = {mu_11:.6f}")

# Save results to a JSON file
import json
with open('/root/tp-agent/work/m32984/capytaine_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to /root/tp-agent/work/m32984/capytaine_results.json")
