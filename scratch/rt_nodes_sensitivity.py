"""Sensitivity: energy residual vs Gauss node count (single N=128 solve)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorbem.finite_depth import finite_depth_wavenumber, propagating_mode_norm
from tensorbem.finite_depth_diffraction import solve_diffraction_indirect
from tensorbem.geometry import PanelMesh

nu, h, a, f = 0.6, 4.0, 1.0, 2.0
g = 9.80665
omega = np.sqrt(nu * g)
k0 = finite_depth_wavenumber(nu, h)
norm = propagating_mode_norm(k0, h)
scale = 1.0j * omega / g * np.cosh(k0 * h) * (-1.0j / (2.0 * k0 * norm))

theta = 2.0 * np.pi * np.arange(128) / 128
verts = np.column_stack((a * np.cos(theta), a * np.sin(theta) - f))
mesh = PanelMesh(verts)
bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=1.0, density=1025.0)

v0 = mesh.vertices
v1 = np.roll(v0, -1, axis=0)
mid = 0.5 * (v0 + v1)
half = 0.5 * (v1 - v0)

for nodes in (2, 4, 8, 16, 32):
    t, w = np.polynomial.legendre.leggauss(nodes)
    x = mid[:, 0][:, None] + t[None, :] * half[:, 0][:, None]
    z = mid[:, 1][:, None] + t[None, :] * half[:, 1][:, None]
    phi0 = np.cosh(k0 * (z + h))
    ds = 0.5 * mesh.lengths[:, None] * w[None, :]
    density = bem.source_density[:, None] * ds * phi0
    plus = scale * np.sum(density * np.exp(-1.0j * k0 * x))
    minus = scale * np.sum(density * np.exp(1.0j * k0 * x))
    eerr = abs(abs(minus) ** 2 + abs(1 + plus) ** 2 - 1)
    print(f"nodes={nodes:3d}  eerr={eerr:.3e}  |R|={abs(minus):.8f}  |T|={abs(1+plus):.8f}")
