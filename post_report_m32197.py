#!/usr/bin/env python3
"""Post the BEM-FLAT-PUNCH-HALFSPACE benchmark report."""

import json
import requests
import base64
from pathlib import Path

# Login
login_url = 'http://127.0.0.1:8010/api/v1/auth/login'
resp = requests.post(login_url, json={'username': 'eco_admin', 'password': 'EcoTest!2026pass'})
token = resp.json()['access_token']
print(f'Got token: {token[:50]}...')

# Load results
results_path = Path('TensorBEM/benchmarks/BEM-FLAT-PUNCH-HALFSPACE/results.json')
with open(results_path) as f:
    data = json.load(f)

# Load figures
fig_dir = Path('TensorBEM/benchmarks/BEM-FLAT-PUNCH-HALFSPACE')
figures = []
for fig_name in ['fig01_pressure.png', 'fig02_convergence.png', 'fig03_load_convergence.png']:
    fig_path = fig_dir / fig_name
    if fig_path.exists():
        with open(fig_path, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
        captions = {
            'fig01_pressure.png': 'Pressure distribution under rigid flat circular punch',
            'fig02_convergence.png': 'Convergence: BEM load vs mesh refinement',
            'fig03_load_convergence.png': 'Convergence of total load P',
        }
        figures.append({
            'name': fig_name,
            'caption': captions[fig_name],
            'png_base64': b64
        })

# Build markdown
markdown_lines = [
    '# BEM-FLAT-PUNCH-HALFSPACE Benchmark Report',
    '',
    '## 1. Case Introduction',
    '',
    'Rigid flat circular punch of radius a pressed into a traction-free elastic half-space with penetration delta. The Boussinesq solution gives the pressure distribution and total load.',
    '',
    'Geometry: Circular punch of radius a = 0.005 m on elastic half-space z >= 0.',
    '',
    'Parameters:',
    '| Parameter | Symbol | Value | Unit |',
    '|-----------|--------|-------|------|',
    '| Young modulus | E | 200 GPa | Pa |',
    '| Poisson ratio | nu | 0.3 | - |',
    '| Punch radius | a | 0.005 | m |',
    '| Penetration | delta | 1e-5 | m |',
    '| Plane-strain modulus | E* | 2.1978e11 | Pa |',
    '',
    'Analytical reference: P = 2*E*·a·delta = 21978.02 N (Boussinesq 1885; Johnson, Contact Mechanics, 1985, Sec 3.3).',
    '',
    '## 2. Method',
    '',
    'Boussinesq half-space BIE-QP with axisymmetric ring elements.',
    '',
    'Formulation:',
    '- Surface discretised into N axisymmetric ring elements with uniform pressure p_j',
    '- Displacement at collocation point r_i from ring element j: w_ij = p_j * (1-nu^2)/(pi*E) * I(r_i, xi_j, Delta_xi_j)',
    '- For r != xi: closed form using complete elliptic integral K(k)',
    '- For r = xi (diagonal): numerical integration with singularity handling',
    '- Rigid punch: uniform displacement w(r) = delta for r < a',
    '- Total load: P = sum_j p_j * 2*pi*xi_j * Delta_xi_j',
    '',
    'Mesh: Cosine-graded ring mesh concentrating elements near the edge r=a.',
    '',
    'Tools: Python 3.11, NumPy, SciPy (ellipk, ellipe, quad), Matplotlib.',
    '',
    '## 3. Results',
    '',
    'Convergence study: Mesh levels N = [100, 200, 400].',
    '',
    '| N elements | P (N) | Rel. error | Condition # | Residual |',
    '|------------|-------|------------|-------------|----------|',
    '| 100 | 21987.48 | 0.0430% | 9.35e+03 | 2.88e-20 |',
    '| 200 | 21982.92 | 0.0223% | 3.74e+04 | 5.70e-20 |',
    '| 400 | 21980.52 | 0.0113% | 1.51e+05 | 1.10e-19 |',
    '',
    'Convergence rate: O(h^0.96) (log-log slope).',
    '',
    'Verdict: PASS - Finest mesh error 0.0113% <= 2.0% tolerance.',
    '',
    '## 4. Figures',
    '',
]

for f in figures:
    markdown_lines.append('![' + f['name'] + '](' + f['name'] + ')')
    markdown_lines.append('')
    markdown_lines.append('**' + f['caption'] + '**')
    markdown_lines.append('')

markdown_lines.extend([
    '## 5. Notes',
    '',
    'The pressure distribution p(r) = E*·delta/(pi·sqrt(a^2-r^2)) has a square-root singularity at the edge r=a, which is correctly captured by the BEM solution.',
    'The diagonal terms of the influence matrix (self-influence of ring elements) require careful numerical integration due to logarithmic singularity at xi_prime = r.',
    'Convergence rate O(h^0.96) is consistent with first-order accuracy of constant-pressure elements.',
    'The solver correctly distinguishes the flat-punch formula (P = 2E*·a·delta) from Hertz contact (P proportional to delta^(3/2)).',
    '',
    '## 6. Error Assessment',
    '',
    '| Quantity | Reference | BEM (N=400) | Rel. Error | < 3%? |',
    '|----------|-----------|-------------|------------|-------|',
    '| Total load P | 21978.02 N | 21980.52 N | 0.0113% | YES |',
    '',
    'The BEM solver achieves 0.0113% error on the total load, well within the 2% tolerance and the 3% paper-grade threshold.',
])

markdown = '\n'.join(markdown_lines)

# Build report
report = {
    'title': 'BEM-FLAT-PUNCH-HALFSPACE: Rigid flat circular punch on elastic half-space',
    'summary': 'PASS - Boussinesq BIE-QP solver computes total load P=21980.5 N for rigid flat circular punch (a=5mm, delta=10um, E=200GPa, nu=0.3) with 0.011% error vs analytical P=21978.0 N (Johnson, Contact Mechanics, 1985, Sec 3.3). Convergence rate O(h^0.96).',
    'scenario_key': 'BEM-FLAT-PUNCH-HALFSPACE',
    'mission_id': 32197,
    'tags': ['TensorBEM', 'benchmark', 'Boussinesq', 'half-space', 'contact', 'flat-punch'],
    'markdown': markdown,
    'figures': figures,
}

# POST report
report_url = 'http://127.0.0.1:8010/api/v1/tensor/reports'
headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}
resp = requests.post(report_url, json=report, headers=headers)
print('Report Status: ' + str(resp.status_code))
print('Response: ' + resp.text[:500])
