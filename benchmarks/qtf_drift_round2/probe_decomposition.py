"""BEM-QTF-DRIFT round-2 probe: decompose the off-diagonal QTF error into the
surface (I1) and waterline (I2) quadratic-pressure terms on one mesh level.

This is a *diagnostic* probe (not the full study): it runs one mesh level and
prints, per frequency pair, the BEM pressure/waterline terms against the
closed-form surface/waterline terms so we can see which term carries the
off-diagonal error that m30071 reported as non-converging.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorbem.cylinder_drift import cylinder_wall_field
from tensorbem.drift import bottom_mounted_cylinder_mesh, panel_surface_gradient
from tensorbem.free_surface_solver3d import solve_diffraction_3d
from tensorbem.qtf_drift import _resolve_normals, waterline_elevations

RHO = 1025.0
G = 9.81
RADIUS = 1.0
KA_GRID = (0.4, 0.6, 0.8)


def closed_form_terms(ka_i: float, ka_j: float) -> dict:
    """Closed-form surface (I1) and waterline (I2) terms of one pair (complex)."""
    a = RADIUS
    n_th = 512
    theta = (2.0 * math.pi / n_th) * np.arange(n_th, dtype=float)
    dtheta = 2.0 * math.pi / n_th
    f_i = cylinder_wall_field(ka_i, theta, m_max=14)
    f_j = cylinder_wall_field(ka_j, theta, m_max=14)
    k_i = ka_i / a
    k_j = ka_j / a
    psi_prod = f_i["psi"] * np.conj(f_j["psi"])
    dtheta_prod = f_i["dpsi_dtheta"] * np.conj(f_j["dpsi_dtheta"])
    i1 = complex(np.sum((dtheta_prod / a**2 + k_i * k_j * psi_prod) * np.cos(theta)) * dtheta)
    i2 = complex(np.sum(psi_prod * np.cos(theta)) * dtheta)
    omega_i = math.sqrt(G * k_i)
    omega_j = math.sqrt(G * k_j)
    t_surface = RHO * 0.25 * (G * G) / (omega_i * omega_j) * (a / (k_i + k_j)) * i1
    t_wl = -RHO * 0.25 * G * a * i2
    return {
        "surface": t_surface,
        "waterline": t_wl,
        "total": t_surface + t_wl,
    }


def bem_terms(mesh, wavenumbers, results) -> dict:
    """BEM pressure and waterline terms (replicating quadratic_qtf internals)."""
    normals = _resolve_normals(mesh)
    areas = np.asarray(mesh.areas, dtype=float)
    grads = []
    elevations = []
    for res in results:
        grad = panel_surface_gradient(
            mesh, np.asarray(res.total_potential, dtype=np.complex128)
        )
        grad = grad - np.einsum("pi,pi->p", grad, normals)[:, None] * normals
        grads.append(grad)
        elevations.append(
            waterline_elevations(
                mesh, res.total_potential,
                wavenumber=float(res.wavenumber), gravity=G,
            )
        )
    grads = np.asarray(grads)
    n_f = len(wavenumbers)
    pair_grad = np.einsum("ipk,jpk->pij", grads, np.conj(grads))
    pressure = (0.25 * RHO) * np.einsum(
        "pij,pk->ijk", pair_grad * areas[:, None, None], normals
    )
    lengths = elevations[0]["lengths"]
    wl_normals = elevations[0]["normals"]
    if lengths.size:
        zeta = np.asarray([e["elevation"] for e in elevations])
        pair_zeta = zeta[:, None, :] * np.conj(zeta)[None, :, :]
        waterline = -(0.25 * RHO * G) * np.einsum(
            "ije,ek->ijk", pair_zeta * lengths[None, None, :], wl_normals
        )
    else:
        waterline = np.zeros((n_f, n_f, 3), dtype=np.complex128)
    return {"pressure": pressure, "waterline": waterline}


def main() -> int:
    n_theta, n_z = 32, 12
    a = RADIUS
    depth = 12.0 / (min(KA_GRID) / a)
    mesh = bottom_mounted_cylinder_mesh(a, depth, n_theta=n_theta, n_z=n_z)
    print(f"mesh: n_theta={n_theta} n_z={n_z} panels={mesh.panel_count} depth={depth:.1f}")
    t0 = time.time()
    results = [solve_diffraction_3d(mesh, k / a, wave_angle=0.0) for k in KA_GRID]
    print(f"solve time: {time.time() - t0:.1f}s")
    bem = bem_terms(mesh, [k / a for k in KA_GRID], results)
    print("\nper-pair decomposition (x-component, complex):")
    print(f"{'pair':>8} {'BEM_pres':>22} {'BEM_wl':>22} {'CF_surf':>22} {'CF_wl':>22} "
          f"{'pres_err':>9} {'wl_err':>9} {'tot_err':>9}")
    for i in range(len(KA_GRID)):
        for j in range(len(KA_GRID)):
            if i == j:
                continue
            cf = closed_form_terms(KA_GRID[i], KA_GRID[j])
            bp = complex(bem["pressure"][i, j, 0])
            bw = complex(bem["waterline"][i, j, 0])
            pres_err = abs(bp - cf["surface"]) / abs(cf["surface"])
            wl_err = abs(bw - cf["waterline"]) / abs(cf["waterline"])
            tot = bp + bw
            tot_err = abs(tot - cf["total"]) / abs(cf["total"])
            print(
                f"({i},{j})  {bp:22.6e} {bw:22.6e} "
                f"{cf['surface']:22.6e} {cf['waterline']:22.6e} "
                f"{pres_err:8.2%} {wl_err:8.2%} {tot_err:8.2%}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
