"""Compare complex, normalized surface pressure to the outgoing spherical wave."""
import json
import numpy as np
from tensorbem.geometry3d import icosphere
from tensorbem.acoustic3d import solve_exterior_neumann

rows = []
for ka in (.1, .5, 1., 2.):
    a = .1
    mesh = icosphere(3 if ka > 1 else 2, a)
    solution = solve_exterior_neumann(mesh, ka/a, 1.)
    pressure = 1j*(ka/a)*np.asarray(solution.phi)
    exact = 1j*ka/(1j*ka-1)
    error = abs(pressure-exact)/abs(exact)
    rows.append(dict(ka=ka, exact=[exact.real,exact.imag], max_error=float(error.max()),
                     surface=[[p.real,p.imag] for p in pressure]))
print(json.dumps(dict(relative_complex_limit=.05,passed=all(row['max_error']<.05 for row in rows),rows=rows),allow_nan=False))
raise SystemExit(0 if all(row["max_error"] < .05 for row in rows) else 1)
