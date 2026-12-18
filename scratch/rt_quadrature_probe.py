"""Probe: is the O(N^-2) energy-balance residual from the midpoint far-field sum?

Recompute R/T for the same BEM density with (a) midpoint sum (current code)
and (b) per-panel Gauss quadrature of the smooth part phi0(z) exp(+- i k0 x).
"""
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


def build_mesh(radius, sub, panels):
    theta = 2.0 * np.pi * np.arange(panels) / panels
    verts = np.column_stack((radius * np.cos(theta), radius * np.sin(theta) - sub))
    return PanelMesh(verts)


def rt_midpoint(mesh, sources):
    x, z = mesh.centers[:, 0], mesh.centers[:, 1]
    phi0 = np.cosh(k0 * (z + h))
    w = sources * mesh.lengths * phi0
    plus = scale * np.sum(w * np.exp(-1.0j * k0 * x))
    minus = scale * np.sum(w * np.exp(1.0j * k0 * x))
    return plus, minus


def rt_gauss(mesh, sources, nodes=8):
    t, w = np.polynomial.legendre.leggauss(nodes)
    v0 = mesh.vertices
    v1 = np.roll(v0, -1, axis=0)
    mid = 0.5 * (v0 + v1)
    half = 0.5 * (v1 - v0)
    L = mesh.lengths
    x = mid[:, 0][:, None] + t[None, :] * half[:, 0][:, None]
    z = mid[:, 1][:, None] + t[None, :] * half[:, 1][:, None]
    phi0 = np.cosh(k0 * (z + h))
    ds = 0.5 * L[:, None] * w[None, :]
    plus = scale * np.sum(sources[:, None] * ds * phi0 * np.exp(-1.0j * k0 * x))
    minus = scale * np.sum(sources[:, None] * ds * phi0 * np.exp(1.0j * k0 * x))
    return plus, minus


for N in (32, 64, 128, 256):
    mesh = build_mesh(a, f, N)
    bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=1.0, density=1025.0)
    p_m, m_m = rt_midpoint(mesh, bem.source_density)
    p_g, m_g = rt_gauss(mesh, bem.source_density)
    e_m = abs(abs(m_m) ** 2 + abs(1 + p_m) ** 2 - 1)
    e_g = abs(abs(m_g) ** 2 + abs(1 + p_g) ** 2 - 1)
    print(f"N={N:4d}  midpoint eerr={e_m:.3e}   gauss eerr={e_g:.3e}   "
          f"|R_m|={abs(m_m):.6f} |R_g|={abs(m_g):.6f} |T_g|={abs(1+p_g):.6f}")
