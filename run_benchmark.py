#!/usr/bin/env python3
"""Run BEM-HULME-HEMISPHERE-LOWKA benchmark and write results to worktree."""
import sys, time, json, math, os

sys.path.insert(0, 'src')
from tensorbem.free_surface_solver3d import solve_radiation_3d
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation
import numpy as np

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2 * math.pi * RADIUS**3 / 3
KA_VALUES = [0.05, 0.1, 0.2, 0.5]
SUBDIVISIONS = 4
REF_TERMS = 144
REF_QUAD_ORDER = 288
REL_TOL = 0.05

mesh = hemisphere_hull_mesh(subdivisions=SUBDIVISIONS, radius=RADIUS)
n_panels = len(mesh.faces)
print(f'Mesh: {n_panels} panels, subdivisions={SUBDIVISIONS}')

results = []
all_pass = True

for ka in KA_VALUES:
    nu = ka / RADIUS  # nu is the wavenumber k = ka/a (mission 31302 fix; 30601 passed ka**2)
    print(f'Running ka={ka:.2f} (nu={nu:.4f})...')
    result = solve_radiation_3d(mesh=mesh, nu=nu, modes=[0, 2], density=DENSITY, gravity=GRAVITY)
    A11 = result.added_mass[0, 0]
    A33 = result.added_mass[1, 1]
    A11_norm = A11 / (DENSITY * EXACT_NABLA)
    A33_norm = A33 / (DENSITY * EXACT_NABLA)
    ref = hulme_hemisphere_radiation(ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY, n_terms=REF_TERMS, quad_order=REF_QUAD_ORDER)
    ref_A11 = ref.surge_added_mass_dimless
    ref_A33 = ref.heave_added_mass_dimless
    err_A11 = abs(A11_norm - ref_A11) / abs(ref_A11) if ref_A11 != 0 else 0.0
    err_A33 = abs(A33_norm - ref_A33) / abs(ref_A33) if ref_A33 != 0 else 0.0
    print(f'  A11: {A11_norm:.6f} (ref: {ref_A11:.6f}, err: {err_A11:.4%})')
    print(f'  A33: {A33_norm:.6f} (ref: {ref_A33:.6f}, err: {err_A33:.4%})')
    if err_A33 > REL_TOL:
        all_pass = False
        print(f'  FAIL: A33 error {err_A33:.4%} > {REL_TOL:.4%}')
    results.append({
        'ka': float(ka), 
        'A11_dimless': float(A11_norm), 
        'A33_dimless': float(A33_norm), 
        'ref_A11': float(ref_A11), 
        'ref_A33': float(ref_A33), 
        'err_A11': float(err_A11), 
        'err_A33': float(err_A33), 
        'pass_A33': bool(err_A33 <= REL_TOL)
    })

# Write to worktree path
out_dir = '/root/tp-agent/work/m30601/TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA'
os.makedirs(out_dir, exist_ok=True)
results_path = os.path.join(out_dir, 'results.json')
with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'Results written to {results_path}')

verdict = {
    'mission_id': 30601, 
    'round': 1, 
    'verdict': 'PASS' if all_pass else 'FAIL', 
    'ref': {'A33_ka0_limit': 8/9, 'source': 'Hulme (1982) J. Fluid Mech. 121:443-463'}, 
    'got': {'A33_ka05': float(results[0]['A33_dimless']), 'A33_ref_ka05': float(results[0]['ref_A33'])}, 
    'rel_error': {'A33_ka05': float(results[0]['err_A33'])}, 
    'tolerance': {'rel_tol': REL_TOL, 'quantity': 'A33/(rho*nabla) at ka=0.05 vs Hulme (1982) reference'}, 
    'repro_cmd': 'PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA', 
    'artifacts': [results_path], 
    'notes': f'Mesh: {n_panels} panels. All A33 errors <= {REL_TOL:.4%}?'
}
verdict_path = os.path.join(out_dir, 'verdict.json')
with open(verdict_path, 'w') as f:
    json.dump(verdict, f, indent=2)
print(f'Verdict written to {verdict_path}')

detailed_path = os.path.join(out_dir, 'lowka_results.json')
with open(detailed_path, 'w') as f:
    json.dump({
        'mesh_panels': n_panels, 
        'subdivisions': SUBDIVISIONS, 
        'density': DENSITY, 
        'gravity': GRAVITY, 
        'radius': RADIUS, 
        'exact_nabla': EXACT_NABLA, 
        'rigid_lid_limit_A33': 8/9, 
        'results': results, 
        'all_pass': bool(all_pass)
    }, f, indent=2)
print(f'Detailed results written to {detailed_path}')
sys.exit(0 if all_pass else 1)
