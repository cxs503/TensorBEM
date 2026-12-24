#!/usr/bin/env python3
"""Generate report figures for BEM-FD-CYL-DIFF-HIGHKA.

Self-contained: re-solves the field data it needs (ka=1.0, 256 panels,
diffraction + MFS) and the mesh-convergence ladder (ka=1.0, 128/512
panels, diffraction only).  If results.json is absent it runs the full
pipeline first (both ka).  Produces:

  fig1_field_ka1.0.png   free-surface elevation (incident / scattered /
                         total) with the cylinder cross-section, ka=1.0
  fig2_forces.png        |Fx|, |Fz|: BEM vs MFS vs Haskind at ka=1.0, 1.5
                         + R/T energy-balance residual
  fig3_convergence.png   BEM force error vs panel count (ka=1.0)

All numbers are computed at run time (zero hand-copy).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorbem.finite_depth import (  # noqa: E402
    finite_depth_wavenumber,
    green_gradient,
)
from tensorbem.finite_depth_diffraction import (  # noqa: E402
    diffraction_reference,
    solve_diffraction_indirect,
)
from tensorbem.geometry import PanelMesh  # noqa: E402

G = 9.80665
RHO = 1025.0
H = 4.0
A = 1.0
RADIUS = 1.0
SUB = 2.0
NU = 1.0  # field figure at ka = 1.0


def build_mesh(radius: float, submergence: float, panels: int) -> PanelMesh:
    theta = 2.0 * np.pi * np.arange(panels) / panels
    verts = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta) - submergence)
    )
    return PanelMesh(verts)


def mfs_source_positions(mesh: PanelMesh, count: int = 32, ratio: float = 0.55):
    centre = np.mean(mesh.centers, axis=0)
    radius = float(np.mean(np.linalg.norm(mesh.centers - centre, axis=1)))
    angle = 2.0 * np.pi * np.arange(count) / count
    return centre + ratio * radius * np.column_stack((np.cos(angle), np.sin(angle)))


def free_surface_elevation(mesh, density, nu, depth, amplitude, x):
    """Total free-surface elevation eta(x) = d(phi_I + phi_S)/dz at z = 0.

    eta_I is analytic (=-i A omega exp(i k0 x)); eta_S is the single-layer
    potential differentiated with the finite-depth Green gradient.
    """
    k0 = finite_depth_wavenumber(nu, depth)
    omega = math.sqrt(nu * G)
    # eta = d(phi)/dt = -i*omega*eta  =>  eta = d(phi)/dz / (-i*omega)
    # at z = 0 (kinematic boundary condition).
    eta_inc = amplitude * np.exp(1.0j * k0 * x)
    x2 = x[:, None]
    z2 = np.full_like(x2, -1e-9)
    gz = green_gradient(
        x2, z2,
        mesh.centers[None, :, 0], mesh.centers[None, :, 1],
        nu, depth,
    )[1]
    eta_scat = gz @ (density * mesh.lengths) / (-1.0j * omega)
    return eta_inc + eta_scat


def main() -> None:
    results_path = _HERE / "results.json"
    if not results_path.exists():
        print("results.json absent -> running full pipeline first")
        import subprocess

        subprocess.run(
            [sys.executable, str(_HERE / "run.py"), "--ka", "1.0", "1.5",
             "--panels", "256", "--json", "results.json"],
            check=True,
        )
    with open(results_path) as fh:
        results = json.load(fh)

    # --- Field data at ka=1.0, 256 panels ---
    mesh = build_mesh(RADIUS, SUB, 256)
    bem = solve_diffraction_indirect(
        mesh, nu=NU, depth=H, amplitude=A, density=RHO, panel_nodes=8,
    )
    mfs = diffraction_reference(
        mesh, nu=NU, depth=H, amplitude=A, source_count=32, density=RHO,
    )
    np.savez(
        _HERE / "field_ka1.0.npz",
        vertices=mesh.vertices,
        bem_density=bem.source_density,
        mfs_strengths=mfs.source_density,
    )

    x = np.linspace(-12.0, 12.0, 1200)
    eta_inc = free_surface_elevation(mesh, np.zeros(256, complex), NU, H, A, x)
    eta_tot = free_surface_elevation(mesh, bem.source_density, NU, H, A, x)
    eta_scat = eta_tot - eta_inc

    # --- Convergence ladder at ka=1.0 (diffraction only) ---
    conv = {}
    for panels in (128, 256, 512):
        m = build_mesh(RADIUS, SUB, panels)
        b = solve_diffraction_indirect(
            m, nu=NU, depth=H, amplitude=A, density=RHO, panel_nodes=8,
        )
        conv[panels] = {
            "Fx_err": float(abs(b.excitation_force[0] - mfs.excitation_force[0])
                            / abs(mfs.excitation_force[0])),
            "Fz_err": float(abs(b.excitation_force[1] - mfs.excitation_force[1])
                            / abs(mfs.excitation_force[1])),
            "eerr": float(abs(b.energy_balance_error)),
        }
        print(f"convergence panels={panels}: {conv[panels]}")
    with open(_HERE / "convergence_data.json", "w") as fh:
        json.dump(conv, fh, indent=2)

    # --- Figure 1: free-surface field ---
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    ax.plot(x, np.real(eta_inc), label="incident", color="tab:blue", lw=1.2)
    ax.plot(x, np.real(eta_scat), label="scattered", color="tab:orange", lw=1.2)
    ax.plot(x, np.real(eta_tot), label="total (BEM)", color="tab:red", lw=1.6)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(RADIUS * np.cos(th), RADIUS * np.sin(th) - SUB, "k-", lw=1.4)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.axhline(-H, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Re[eta] (m)")
    ax.set_title("Free-surface elevation, ka=1.0, h=4 m, a=1 m, f=2 m")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(_HERE / "fig1_field_ka1.0.png")
    plt.close(fig)

    # --- Figure 2: force comparison + energy balance ---
    ka_list = [k for k in results["per_ka"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    ax = axes[0]
    width = 0.26
    xpos = np.arange(len(ka_list))
    for comp, off, color in (("Fx", -width, "tab:blue"),
                             ("Fz", 0.0, "tab:red")):
        bem_v = [results["per_ka"][k]["got_bem"][comp]["abs"] for k in ka_list]
        mfs_v = [results["per_ka"][k]["ref_mfs"][comp]["abs"] for k in ka_list]
        ax.bar(xpos + off - 0.02, bem_v, width, label=f"BEM {comp}", color=color, alpha=0.85)
        ax.bar(xpos + off + 0.02, mfs_v, width, label=f"MFS {comp}", color=color,
               alpha=0.45, hatch="//")
    haskind_v = [results["per_ka"][k]["ref_haskind"]["Fz"]["abs"] for k in ka_list]
    ax.bar(xpos + width + 0.02, haskind_v, width, label="Haskind Fz",
           color="tab:green", alpha=0.7)
    ax.set_xticks(xpos)
    ax.set_xticklabels([k.replace("ka_", "ka=") for k in ka_list])
    ax.set_ylabel("|force| (N per unit amplitude)")
    ax.set_title("Exciting force: BEM vs MFS vs Haskind")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    eerr_bem = [results["per_ka"][k]["got_bem"]["energy_balance_error"] for k in ka_list]
    eerr_mfs = [results["per_ka"][k]["ref_mfs"]["energy_balance_error"] for k in ka_list]
    ax.semilogy(xpos - 0.15, [abs(v) for v in eerr_bem], "o-",
                label="BEM |R|$^2$+|T|$^2$-1", color="tab:red")
    ax.semilogy(xpos + 0.15, [abs(v) for v in eerr_mfs], "s-",
                label="MFS |R|$^2$+|T|$^2$-1", color="tab:blue")
    ax.axhline(1e-6, color="k", ls="--", lw=1.0, label="tolerance 1e-6")
    ax.set_xticks(xpos)
    ax.set_xticklabels([k.replace("ka_", "ka=") for k in ka_list])
    ax.set_ylabel("|energy-balance residual|")
    ax.set_title("R/T energy balance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(_HERE / "fig2_forces.png")
    plt.close(fig)

    # --- Figure 3: mesh convergence ---
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    panels_list = sorted(conv)
    ax.semilogy(panels_list, [conv[p]["Fx_err"] for p in panels_list], "o-",
                label="|Fx| error vs MFS", color="tab:blue")
    ax.semilogy(panels_list, [conv[p]["Fz_err"] for p in panels_list], "s-",
                label="|Fz| error vs MFS", color="tab:red")
    ax.axhline(0.02, color="k", ls="--", lw=1.0, label="tolerance 0.02")
    ax.set_xlabel("panel count")
    ax.set_xscale("log")
    ax.set_xticks(panels_list)
    ax.set_xticklabels(panels_list)
    ax.set_ylabel("relative error (BEM vs MFS)")
    ax.set_title("Mesh convergence, ka=1.0")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(_HERE / "fig3_convergence.png")
    plt.close(fig)

    print("figures written to", _HERE)


if __name__ == "__main__":
    main()
