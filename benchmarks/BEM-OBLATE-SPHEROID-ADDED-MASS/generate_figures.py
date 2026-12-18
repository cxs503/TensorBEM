#!/usr/bin/env python3
"""Generate report figures for BEM-OBLATE-SPHEROID-ADDED-MASS (round 1).

Reads the machine-written results.json (solver output, zero hand-copy) and
produces two PNG figures:

1. fig_convergence.png -- added-mass relative error vs panel count
   (80/320/1280) for the three translation axes, with the 2 % tolerance gate
   and the thin-disk asymptote reference.
2. fig_axial_compare.png -- recovered A_zz (near-disk) vs the Lamb closed form
   and the (8/3) rho a^3 thin-disk asymptote, plus A_xx = A_yy vs Lamb.

Figures are written to this benchmark directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]

results = json.loads((BENCH_DIR / "results.json").read_text(encoding="utf-8"))
summary = results["summary"]
rows = summary["rows"]
ref = summary["ref"]

# --- Figure 1: convergence of the added-mass relative error ---
fig, ax = plt.subplots(figsize=(7, 5))
panels = [r["panels"] for r in rows]
for axis, label in (("x", "A_xx (equatorial)"), ("y", "A_yy (equatorial)"), ("z", "A_zz (near-disk)")):
    rel = [r["axes"][axis]["added_mass_relative_error"] for r in rows]
    ax.semilogx(panels, rel, marker="o", label=label)
ax.axhline(0.02, color="red", ls="--", lw=1.2, label="tolerance 2 %")
ax.set_xlabel("panels (icosphere, 20*4^subdivisions)")
ax.set_ylabel("added-mass relative error |got-ref|/|ref|")
ax.set_title("Oblate spheroid (1,1,0.1) added mass: BEM vs Lamb closed form")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(BENCH_DIR / "fig_convergence.png", dpi=150)
plt.close(fig)

# --- Figure 2: axial added mass vs Lamb and thin-disk asymptote ---
fig, ax = plt.subplots(figsize=(7, 5))
finest = max(r["subdivisions"] for r in rows)
fr = next(r for r in rows if r["subdivisions"] == finest)
got = {axis: fr["axes"][axis]["added_mass"] for axis in ("x", "y", "z")}
exact = {axis: fr["axes"][axis]["exact_added_mass"] for axis in ("x", "y", "z")}

# A_zz vs thin-disk asymptote (8/3) rho a^3
disk = ref["A_disk"]
ax.bar(["A_xx", "A_yy", "A_zz"], [got["x"], got["y"], got["z"]],
       color=["steelblue", "steelblue", "darkorange"], alpha=0.75, label="BEM (1280 panels)")
ax.plot([0, 1, 2], [exact["x"], exact["y"], exact["z"]], "k*", ms=12,
        label="Lamb closed form")
ax.axhline(disk, color="green", ls=":", lw=1.5,
           label=f"thin-disk asymptote (8/3) rho a^3 = {disk:.1f} kg")
ax.set_ylabel("added mass (kg)")
ax.set_title("Near-disk oblate spheroid: A_zz = 97.14 % of thin-disk limit")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["A_xx", "A_yy", "A_zz"])
ax.grid(True, axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(BENCH_DIR / "fig_axial_compare.png", dpi=150)
plt.close(fig)

print("figures written:")
for p in (BENCH_DIR / "fig_convergence.png", BENCH_DIR / "fig_axial_compare.png"):
    print(f"  {p} ({p.stat().st_size} bytes)")
