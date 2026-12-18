import sys
sys.path.insert(0, "/root/tp-agent/work/m32902/src")
import numpy as np
from tensorbem.finite_depth_diffraction import diffraction_reference
from tensorbem.geometry import PanelMesh

nu, h, a, f = 0.6, 4.0, 1.0, 2.0
A, rho = 1.0, 1025.0

def build_mesh(radius, sub, panels):
    theta = 2*np.pi*np.arange(panels)/panels
    verts = np.column_stack((radius*np.cos(theta), radius*np.sin(theta)-sub))
    return PanelMesh(verts)

m = build_mesh(a, f, 64)
for i in range(3):
    r = diffraction_reference(m, nu=nu, depth=h, amplitude=A, source_count=32, density=rho)
    Fz = r.excitation_force[1]
    print(f"run{i}: |Fz|={abs(Fz):.6f} resid={r.relative_residual:.3e} cond={r.condition_number:.3e}")

# Also test with explicit modes to see if it changes
for modes in [None, 256, 512]:
    r = diffraction_reference(m, nu=nu, depth=h, amplitude=A, source_count=32, density=rho, modes=modes)
    Fz = r.excitation_force[1]
    print(f"modes={modes}: |Fz|={abs(Fz):.6f} resid={r.relative_residual:.3e}")
