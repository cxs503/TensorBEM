#!/usr/bin/env python3
"""Render the m33002 report figures from committed artifacts (zero hand-copying).

Figures
-------
1. ``convergence.png``: horizontal-force relative error vs panel count
   (log-log) with the O(h^2) reference line -- from ``results.json``.
2. ``depth_sensitivity.png``: |F_x|/(rho g A a) vs h/a, BEM (256 panels) vs
   MacCamy-Fuchs closed form -- recomputed here, closed form from
   ``tensorbem.analytic``.
3. ``surface_potential.png``: 2-D total potential varphi(a, theta) on the
   cylinder surface, BEM (512 panels) vs closed-form Fourier series.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from tensorbem.analytic import (  # noqa: E402
    maccamy_fuchs_diffraction,
    maccamy_fuchs_surface_potential,
)
from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.helmholtz import solve_vertical_cylinder_diffraction  # noqa: E402

CASE_DIR = _REPO / "benchmarks" / "BEM-MACCAMY-FUCHS-FINITE-DEPTH"
OUT_DIR = _REPO / "docs" / "m33002"
OUT_DIR.mkdir(parents=True, exist_ok=True)

results = json.loads((CASE_DIR / "results.json").read_text())
a = results["params"]["a_m"]
h = results["params"]["h_over_a"] * a
ka = results["params"]["ka"]
rho = results["params"]["rho_kg_m3"]
g = results["params"]["g_m_s2"]
k = ka / a
scale = rho * g * 1.0 * a

# ---------------------------------------------------------------- figure 1
conv = results["convergence"]
panels = [row["panels"] for row in conv]
errors = [row["Fx_relative_error"] for row in conv]
hmax = [row["h_max"] for row in conv]

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.loglog(hmax, errors, "o-", color="tab:blue", lw=1.6, ms=6,
          label="BEM relative error of $|F_x|$")
ref_line = [errors[0] * (hmax[0] / x) ** 2 for x in hmax]
ax.loglog(hmax, ref_line, "k--", lw=1.0, label="$O(h^2)$ reference")
ax.set_xlabel("max panel length $h_{max}$ (m)")
ax.set_ylabel("relative error of $|F_x|$")
ax.set_title("MacCamy-Fuchs finite depth (ka=1, h/a=1): mesh convergence")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "convergence.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
depths = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, math.inf]
ref_vals, bem_vals = [], []
for h_over_a in depths:
    hh = h_over_a * a
    ref = maccamy_fuchs_diffraction(ka, radius=a, depth=hh, amplitude=1.0,
                                    density=rho, gravity=g)
    ref_vals.append(abs(complex(ref["force_x"])) / scale)
    mesh = regular_polygon(256, radius=a)
    sol = solve_vertical_cylinder_diffraction(mesh, k, depth=hh, amplitude=1.0,
                                              density=rho, gravity=g,
                                              chief_points="auto")
    bem_vals.append(abs(complex(sol.force[0])) / scale)

xs = [d if math.isfinite(d) else 12.0 for d in depths]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(xs, ref_vals, "k-", lw=1.6, label="MacCamy-Fuchs closed form")
ax.plot(xs, bem_vals, "o", color="tab:red", ms=6, mfc="none",
        label="BEM (256 panels)")
ax.set_xlabel("$h/a$ (last point: deep water)")
ax.set_ylabel("$|F_x| / (\\rho g A a)$")
ax.set_title("Depth sensitivity at ka = 1 (BEM error depth-independent)")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "depth_sensitivity.png", dpi=100)
plt.close(fig)

# ---------------------------------------------------------------- figure 3
mesh = regular_polygon(512, radius=a)
sol = solve_vertical_cylinder_diffraction(mesh, k, depth=h, amplitude=1.0,
                                          density=rho, gravity=g,
                                          chief_points="auto")
angles = np.arctan2(mesh.centers[:, 1], mesh.centers[:, 0])
phi_bem = sol.helmholtz.total_potential
phi_exact = maccamy_fuchs_surface_potential(ka, angles)
order = np.argsort(angles)
th = angles[order]
bem_r, bem_i = phi_bem[order].real, phi_bem[order].imag
ex_r, ex_i = phi_exact[order].real, phi_exact[order].imag

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ax, b, e, lab in (
    (axes[0], bem_r, ex_r, "Re $\\varphi(a,\\theta)$"),
    (axes[1], bem_i, ex_i, "Im $\\varphi(a,\\theta)$"),
):
    ax.plot(np.degrees(th), e, "k-", lw=1.6, label="closed form")
    ax.plot(np.degrees(th), b, ".", color="tab:blue", ms=3, alpha=0.5,
            label="BEM (512 panels)")
    ax.set_xlabel("$\\theta$ (deg)")
    ax.set_title(lab)
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.suptitle("Surface potential, beam waves (ka = 1, h/a = 1)")
fig.tight_layout()
fig.savefig(OUT_DIR / "surface_potential.png", dpi=100)
plt.close(fig)

print("figures written to", OUT_DIR)
for p in sorted(OUT_DIR.glob("*.png")):
    print(" ", p.name, p.stat().st_size, "bytes")
