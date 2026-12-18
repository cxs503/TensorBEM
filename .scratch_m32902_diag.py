import sys, math, time
sys.path.insert(0, "/root/tp-agent/work/m32902/src")
import numpy as np
from tensorbem.finite_depth_diffraction import (
    diffraction_reference, solve_diffraction_indirect, haskind_excitation_force,
)
from tensorbem.finite_depth_solver import solve_radiation_indirect
from tensorbem.geometry import PanelMesh

nu, h, a, f = 0.6, 4.0, 1.0, 2.0
A, rho, g = 1.0, 1025.0, 9.80665

def build_mesh(radius, sub, panels):
    theta = 2*np.pi*np.arange(panels)/panels
    verts = np.column_stack((radius*np.cos(theta), radius*np.sin(theta)-sub))
    return PanelMesh(verts)

# MFS reference (fixed)
mfs_mesh = build_mesh(a, f, 64)
t0=time.time()
mfs = diffraction_reference(mfs_mesh, nu=nu, depth=h, amplitude=A, source_count=32, density=rho)
F_mfs = mfs.excitation_force[1]
print(f"MFS |Fz|={abs(F_mfs):.6f} cond={mfs.condition_number:.3e} resid={mfs.relative_residual:.3e}  ({time.time()-t0:.1f}s)")

# BEM convergence
prev=None
for N in [64,128,256,512]:
    t0=time.time()
    mesh = build_mesh(a,f,N)
    bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=A, density=rho, panel_nodes=8)
    Fz = bem.excitation_force[1]
    err = abs(abs(Fz)-abs(F_mfs))/abs(F_mfs)
    dt=time.time()-t0
    line=f"N={N:4d} |Fz|={abs(Fz):.6f} err={err:.6e} cond={bem.condition_number:.3e} resid={bem.relative_residual:.3e} eerr={bem.energy_balance_error:.3e} ({dt:.1f}s)"
    if prev is not None:
        order = math.log(prev[1]/err)/math.log(N/prev[0])
        line += f"  local_order={order:.4f}"
    print(line)
    prev=(N,err)

# Haskind reciprocity at N=256
t0=time.time()
mesh = build_mesh(a,f,256)
rad = solve_radiation_indirect(mesh, nu=nu, depth=h, direction="heave", density=rho, panel_nodes=8)
Fh = haskind_excitation_force(mesh, rad, nu=nu, depth=h, amplitude=A, density=rho)
bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=A, density=rho, panel_nodes=8)
Fb = bem.excitation_force[1]
print(f"\nHaskind |Fz|={abs(Fh):.6f}  BEM |Fz|={abs(Fb):.6f}  MFS |Fz|={abs(F_mfs):.6f}")
print(f"Haskind vs BEM rel diff = {abs(abs(Fh)-abs(Fb))/abs(Fb):.6e}")
print(f"Haskind vs MFS rel diff = {abs(abs(Fh)-abs(F_mfs))/abs(F_mfs):.6e}")
print(f"BEM vs MFS rel diff     = {abs(abs(Fb)-abs(F_mfs))/abs(F_mfs):.6e}")
print(f"  (complex) Haskind={Fh:.6e}  BEM={Fb:.6e}  MFS={F_mfs:.6e}")
