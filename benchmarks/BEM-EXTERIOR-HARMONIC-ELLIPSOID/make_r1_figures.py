#!/usr/bin/env python3
"""R1 report figures for BEM-EXTERIOR-HARMONIC-ELLIPSOID (numbers injected from results.json)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
data = json.load(open(HERE / "results.json"))
figdir = HERE / "figures"
figdir.mkdir(exist_ok=True)

names = {
    "z": ("l=1  (z)", "#1f77b4"),
    "2z2-x2-y2": ("l=2  (2z$^2$-x$^2$-y$^2$)", "#d62728"),
    "z(2z2-3x2-3y2)": ("l=3  (z(2z$^2$-3x$^2$-3y$^2$))", "#2ca02c"),
}

# ---- Figure 1: convergence of graded metrics --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
for name, (label, color) in names.items():
    rows = data["cases"][name]["results"]
    panels = [r["panels"] for r in rows]
    err = [r["surface_potential_rel_l2_error"] for r in rows]
    ax.loglog(panels, err, "o-", color=color, label=label, lw=1.6, ms=5)
ax.axhline(0.02, color="k", ls="--", lw=1.0, label="tolerance 2%")
ax.set_xlabel("panels")
ax.set_ylabel("surface potential rel. L2 error")
ax.set_title("Surface potential convergence (graded)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)

ax = axes[1]
for name, (label, color) in names.items():
    rows = data["cases"][name]["results"]
    panels = [r["panels"] for r in rows]
    err = [r["flux_ratio"] for r in rows]
    ax.loglog(panels, err, "s-", color=color, label=label, lw=1.6, ms=5)
ax.axhline(1e-3, color="k", ls="--", lw=1.0, label="tolerance 1e-3")
ax.set_xlabel("panels")
ax.set_ylabel("|net flux| / sum|q| area")
ax.set_title("Gauss flux conservation (graded)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.suptitle(
    "BEM-EXTERIOR-HARMONIC-ELLIPSOID — R1 independent re-verification (m33082), ellipsoid (1.5, 1.0, 0.75)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(figdir / "r1_convergence.png", dpi=95)
plt.close(fig)

# ---- Figure 2: probe field BEM vs exact --------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))
probe_labels = ["(0,0,2.5)", "(2.5/√2,0,2.5/√2)", "(2.5,0,0)", "(0,0,4.0)"]
for ax, (name, (label, color)) in zip(axes, names.items()):
    row = [r for r in data["cases"][name]["results"] if r["subdivisions"] == 3][0]
    exact = [pp["exact"] for pp in row["per_probe"]]
    bem = [pp["bem"] for pp in row["per_probe"]]
    x = np.arange(len(exact))
    w = 0.38
    ax.bar(x - w / 2, exact, w, label="exact (closed form)", color="0.75")
    ax.bar(x + w / 2, bem, w, label="BEM (1280 panels)", color=color)
    for i, (e, b) in enumerate(zip(exact, bem)):
        if abs(e) > 1e-15:
            rel = abs(b - e) / abs(e)
            ax.text(i, max(e, b) * 1.12 if e > 0 else min(e, b) * 1.12, f"{rel:.2%}",
                    ha="center", fontsize=7)
    ax.set_xticks(x, probe_labels, fontsize=7, rotation=18)
    ax.set_title(f"{label}  (rel L2 {row['probe_field_rel_l2_error']:.2%})", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle("Exterior probe field: BEM vs exact Kelvin-transform value (subdivisions=3)", fontsize=10)
fig.tight_layout()
fig.savefig(figdir / "r1_probe_field.png", dpi=95)
plt.close(fig)
print("figures written:", sorted(p.name for p in figdir.glob("*.png")))
