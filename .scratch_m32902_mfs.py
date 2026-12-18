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

for Nsrc in [32]:
    for Nmesh in [64]:
        m = build_mesh(a, f, Nmesh)
        r = diffraction_reference(m, nu=nu, depth=h, amplitude=A, source_count=Nsrc, density=rho)
        Fz = r.excitation_force[1]
        print(f"sources={Nsrc} mesh={Nmesh}: |Fz|={abs(Fz):.6f} Fz={Fz:.6e}")
        print(f"  |R|={abs(r.reflection_coefficient):.6f} |T|={abs(r.transmission_coefficient):.6f} eerr={r.energy_balance_error:.3e} cond={r.condition_number:.3e} resid={r.relative_residual:.3e}")
