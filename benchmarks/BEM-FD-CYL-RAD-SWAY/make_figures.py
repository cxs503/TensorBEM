#!/usr/bin/env python3
"""Render report figures for BEM-FD-CYL-RAD-SWAY from results.json (zero hand-copy)."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
per = res["per_depth"]
conv = res["convergence_probe_h4"]
ref = res["ref"]

depths = []
bem_A, bem_B, mfs_A, mfs_B, split = [], [], [], [], []
for key, e in per.items():
    h = float(key.split("=")[1])
    depths.append(h)
    bem_A.append(e["A_bem_kg_per_m"])
    bem_B.append(e["B_bem_kg_per_ms"])
    mfs_A.append(e["A_mfs_kg_per_m"])
    mfs_B.append(e["B_mfs_kg_per_ms"])
    split.append(e["heave_sway_split_A"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.plot(depths, bem_A, "o-", label="BEM A (sway)")
ax.plot(depths, mfs_A, "s--", label="MFS A (sway)")
ax.axhline(ref["A_ursell_deep_water_kg_per_m"], color="k", ls=":",
           label=f"Ursell deep-water A = {ref['A_ursell_deep_water_kg_per_m']:.1f}")
ax.set_xlabel("depth h (m)")
ax.set_ylabel("added mass A (kg/m)")
ax.set_title("Sway added mass vs depth (ka=0.6, a=1 m, f=2 m)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(depths, bem_B, "o-", label="BEM B (sway)")
ax.plot(depths, mfs_B, "s--", label="MFS B (sway)")
ax.axhline(ref["B_ursell_deep_water_kg_per_ms"], color="k", ls=":",
           label=f"Ursell deep-water B = {ref['B_ursell_deep_water_kg_per_ms']:.1f}")
ax.set_xlabel("depth h (m)")
ax.set_ylabel("damping B (kg/(m*s))")
ax.set_title("Sway damping vs depth")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_depth_trend.png", dpi=95)
print("wrote fig_depth_trend.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
Ns = [int(k.split("=")[1]) for k in conv]
errs = [conv[k]["rel_error_A"] * 100 for k in conv]
ax.semilogy(Ns, errs, "o-")
ax.set_xlabel("panel count N")
ax.set_ylabel("rel. error of A vs MFS (%)")
ax.set_title("Convergence at h=4 m (sway A)")
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(depths, split, "o-")
ax.axhline(1.0, color="k", ls=":", label="deep-water limit (heave=sway)")
ax.set_xlabel("depth h (m)")
ax.set_ylabel("A_heave / A_sway")
ax.set_title("Heave-sway split vanishes only in deep water")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_convergence_split.png", dpi=95)
print("wrote fig_convergence_split.png")
