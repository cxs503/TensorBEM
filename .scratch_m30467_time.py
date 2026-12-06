#!/usr/bin/env python3
import sys, time
sys.path.insert(0, "src")
import numpy as np
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import solve_helmholtz_diffraction, assemble_helmholtz_double_layer, assemble_helmholtz_single_layer
import math

a = 0.1
for panels in (128, 512, 1024):
    k = 1.0 / a
    mesh = regular_polygon(panels, a)
    t0 = time.perf_counter()
    res = solve_helmholtz_diffraction(mesh, k, incident_angle=0.0, panel_nodes=12, chief_points="auto")
    t1 = time.perf_counter()
    # far field at 3 points
    r_far = 10*a
    angles = np.array([0.0, math.pi/2, math.pi])
    pts = np.column_stack((r_far*np.cos(angles), r_far*np.sin(angles)))
    h = assemble_helmholtz_double_layer(mesh, k, targets=pts, panel_nodes=12)
    s = assemble_helmholtz_single_layer(mesh, k, targets=pts, panel_nodes=12)
    t2 = time.perf_counter()
    print(f"panels={panels}: solve={t1-t0:.2f}s farfield_assemble={t2-t1:.2f}s", flush=True)
