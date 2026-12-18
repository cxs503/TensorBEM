#!/usr/bin/env python3
"""Independent quadrature-order sensitivity check (R1 audit, mission 32792).

Runs the same BEM solve as run.py at a coarse mesh (subdivisions=3, 1280
panels) for quadrature orders 4, 6 and 8, to confirm the finest-mesh result
is not sensitive to the quadrature setting.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tensorbem.analytic import ellipsoid_added_moment_of_inertia
from tensorbem.geometry3d import ellipsoid_mesh
from tensorbem.solver3d import compute_added_mass_matrix_3d

AXES = (1.5, 1.0, 0.75)
RHO = 1025.0
SUB = 3

mesh = ellipsoid_mesh(SUB, AXES)
ref = ellipsoid_added_moment_of_inertia(AXES, RHO)
out = {"subdivisions": SUB, "panels": mesh.panel_count, "ref": ref.tolist(), "runs": {}}
for qo in (4, 6, 8):
    res = compute_added_mass_matrix_3d(mesh, density=RHO, center=(0, 0, 0),
                                       quadrature_order=qo)
    got = np.diag(res.added_mass_matrix)[3:6]
    out["runs"][f"qo{qo}"] = {
        "got": got.tolist(),
        "rel_error": (np.abs(got - ref) / np.abs(ref)).tolist(),
        "condition_number": res.condition_number,
        "max_rel_residual": res.max_relative_residual_l2,
    }
p = Path(__file__).parent / "sensitivity_qo.json"
p.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
