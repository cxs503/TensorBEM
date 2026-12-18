#!/usr/bin/env python3
"""Generate report figures for BEM-FD-CYL-DIFF (all data computed, zero hand-typing)."""
import sys, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
from tensorbem.geometry import PanelMesh
from tensorbem.finite_depth import finite_depth_wavenumber, green_function, propagating_mode_norm
from tensorbem.finite_depth_solver import solve_radiation_indirect
from tensorbem.finite_depth_diffraction import (
    solve_diffraction_indirect, haskind_excitation_force, diffraction_reference)

a, h, f, nu, A, rho, g = 1.0, 4.0, 2.0, 0.6, 1.0, 1025.0, 9.80665
omega = math.sqrt(nu * g)
k0 = finite_depth_wavenumber(nu, h)
OUT = Path(__file__).resolve().parent

def build_mesh(N):
    theta = 2*np.pi*np.arange(N)/N
    return PanelMesh(np.column_stack((a*np.cos(theta), a*np.sin(theta)-f)))

# ---------- convergence study (32/64/128/256) ----------
# The fix (m32855) replaced the midpoint far-field sum with per-panel Gauss
# quadrature.  Both residuals are read from the *same* solve so the only
# difference is the far-field integrator.
def midpoint_eerr(mesh, sources):
    # pre-fix far-field reading: midpoint sum of the panel densities.  The
    # scale factor is the same one the module uses for the mode amplitudes.
    norm = propagating_mode_norm(k0, h)
    scale = 1.0j * omega / g * np.cosh(k0 * h) * (-1.0j / (2.0 * k0 * norm))
    x, z = mesh.centers[:, 0], mesh.centers[:, 1]
    phi0 = np.cosh(k0 * (z + h))
    w = sources * mesh.lengths * phi0
    plus = scale * np.sum(w * np.exp(-1.0j * k0 * x))
    minus = scale * np.sum(w * np.exp(1.0j * k0 * x))
    return abs(abs(minus) ** 2 + abs(1 + plus) ** 2 - 1)

Ns = [32, 64, 128, 256]
eerr_gauss, eerr_mid, relF, eerr_mfs = [], [], [], []
for N in Ns:
    mesh = build_mesh(N)
    rad = solve_radiation_indirect(mesh, nu=nu, depth=h, direction="heave",
                                  density=rho, panel_nodes=8)
    Fh = haskind_excitation_force(mesh, rad, nu=nu, depth=h, amplitude=A, density=rho)
    bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=A,
                                     density=rho, panel_nodes=8)
    mfs = diffraction_reference(mesh, nu=nu, depth=h, amplitude=A,
                                source_count=32, density=rho)
    eerr_gauss.append(abs(bem.energy_balance_error))
    eerr_mid.append(midpoint_eerr(mesh, bem.source_density))
    relF.append(abs(bem.excitation_force[1]-Fh)/abs(Fh))
    eerr_mfs.append(abs(mfs.energy_balance_error))
    print(f"N={N} eerr_gauss={eerr_gauss[-1]:.3e} eerr_mid={eerr_mid[-1]:.3e} "
          f"relF={relF[-1]:.3e} eerr_mfs={eerr_mfs[-1]:.3e}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(Ns, eerr_mid, "o-", color="tab:orange", label="BEM, midpoint sum (pre-fix)")
ax[0].loglog(Ns, eerr_gauss, "s-", color="tab:red", label="BEM, Gauss per panel (post-fix)")
ax[0].loglog(Ns, eerr_mfs, "^--", color="tab:blue", label="MFS (independent)")
ax[0].axhline(1e-6, color="k", lw=1, ls=":", label="threshold $10^{-6}$")
ax[0].set_xlabel("panel count N"); ax[0].set_ylabel("energy-balance residual")
ax[0].set_title("R/T energy balance vs resolution"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].loglog(Ns, relF, "o-", color="tab:green")
ax[1].axhline(0.05, color="k", lw=1, ls=":", label="rel_tol $5\\times10^{-2}$")
ax[1].set_xlabel("panel count N"); ax[1].set_ylabel("rel. error vs Haskind force")
ax[1].set_title("Excitation force vs Haskind reciprocity"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.suptitle(f"BEM-FD-CYL-DIFF convergence (ka={nu}, h={h} m, a={a} m, f={f} m)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT/"fig1_convergence.png", dpi=130)
plt.close(fig)
print("fig1 saved")

# ---------- 128-panel solution: surface field + 2-D contour ----------
N = 128
mesh = build_mesh(N)
bem = solve_diffraction_indirect(mesh, nu=nu, depth=h, amplitude=A, density=rho, panel_nodes=8)
mfs = diffraction_reference(mesh, nu=nu, depth=h, amplitude=A, source_count=32, density=rho)

# surface field: total potential along the cylinder (angle 0..2pi)
theta = np.linspace(0, 2*np.pi, 361, endpoint=False)
sx = a*np.cos(theta); sz = a*np.sin(theta)-f
# incident potential on the surface
k0h = k0*h
phi_inc_s = -(1j*g*A/omega)*np.cosh(k0*(sz+h))/math.cosh(k0h)*np.exp(1j*k0*sx)
# scattered potential on the surface from BEM panel sources
G_s = green_function(sx[:,None], sz[:,None],
                     mesh.centers[None,:,0], mesh.centers[None,:,1], nu, h)
phi_scat_s = G_s @ (bem.source_density*mesh.lengths)
phi_tot_s = phi_inc_s + phi_scat_s
G_s_m = green_function(sx[:,None], sz[:,None],
                       mesh.centers[None,:,0], mesh.centers[None,:,1], nu, h)
# MFS scattered potential on the surface (point sources)
src = np.mean(mesh.centers, axis=0)
rad_ = float(np.mean(np.linalg.norm(mesh.centers-src, axis=1)))
ang = 2*np.pi*np.arange(32)/32
sxy = src + 0.55*rad_*np.column_stack((np.cos(ang), np.sin(ang)))
G_m = green_function(sx[:,None], sz[:,None], sxy[None,:,0], sxy[None,:,1], nu, h)
phi_scat_m = G_m @ mfs.source_density
phi_tot_m = phi_inc_s + phi_scat_m

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
deg = np.degrees(theta)
ax[0].plot(deg, np.real(phi_tot_s), "-", color="tab:red", label="BEM Re $\\phi$")
ax[0].plot(deg, np.real(phi_tot_m), "--", color="tab:blue", label="MFS Re $\\phi$")
ax[0].set_xlabel("angle (deg)"); ax[0].set_ylabel("Re total potential")
ax[0].set_title("Surface potential (BEM vs MFS)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].plot(deg, np.imag(phi_tot_s), "-", color="tab:red", label="BEM Im $\\phi$")
ax[1].plot(deg, np.imag(phi_tot_m), "--", color="tab:blue", label="MFS Im $\\phi$")
ax[1].set_xlabel("angle (deg)"); ax[1].set_ylabel("Im total potential")
ax[1].set_title("Surface potential imaginary part"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.suptitle("Total potential on the cylinder surface (N=128)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT/"fig2_surface_field.png", dpi=130)
plt.close(fig)
print("fig2 saved")

# 2-D contour of Re(total potential) on a coarse grid
gx = np.linspace(-3.5, 3.5, 41)
gz = np.linspace(-3.9, -0.05, 26)
GX, GZ = np.meshgrid(gx, gz)
phi_inc_g = (-(1j*g*A/omega)*np.cosh(k0*(GZ+h))/math.cosh(k0h)*np.exp(1j*k0*GX))
# scattered: sum over panels  (grid x panels)
Gg = green_function(GX.ravel()[:,None], GZ.ravel()[:,None],
                    mesh.centers[None,:,0], mesh.centers[None,:,1], nu, h)
phi_scat_g = (Gg @ (bem.source_density*mesh.lengths)).reshape(GX.shape)
phi_tot_g = phi_inc_g + phi_scat_g
fig, ax = plt.subplots(figsize=(7.2, 5.2))
cs = ax.contourf(GX, GZ, np.real(phi_tot_g), levels=24, cmap="RdBu_r")
ax.contour(GX, GZ, np.real(phi_tot_g), levels=12, colors="k", linewidths=.4, alpha=.6)
th = np.linspace(0, 2*np.pi, 200)
ax.plot(a*np.cos(th), a*np.sin(th)-f, "k-", lw=1.5, label="cylinder (a=1, f=2)")
ax.axhline(0, color="b", lw=1); ax.axhline(-h, color="g", lw=1)
ax.text(3.3, 0.02, "free surface", color="b", fontsize=8)
ax.text(3.3, -h+0.05, "bottom", color="g", fontsize=8)
ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.set_title("Re total potential, finite-depth diffraction (N=128)")
ax.legend(fontsize=8, loc="lower right"); ax.set_aspect("equal")
fig.colorbar(cs, ax=ax, label="Re $\\phi$")
fig.tight_layout()
fig.savefig(OUT/"fig3_field_contour.png", dpi=130)
plt.close(fig)
print("fig3 saved")
print("ALL FIGURES DONE")
