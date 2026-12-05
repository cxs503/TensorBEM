#!/usr/bin/env python3
"""Generate the two report figures from results.json (zero hand-copy)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / "results.json").read_text())

Q = ("A11_dimless", "B11_dimless", "A33_dimless", "B33_dimless", "Fx_dimless", "Fz_dimless")
LABEL = ("A11", "B11", "A33", "B33", "|Fx|", "|Fz|")
ref = r["reference_routes"]["routes"]["R1_canonical"]
bem = r["bem"]["values"]
cap = r["independent_axis"]["values"] if r.get("independent_axis") else None
per = r["per_quantity"]

# --- Figure 1: BEM vs reference vs capytaine (grouped bars) -----------------
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(Q))
w = 0.26
v_ref = [ref[k] for k in Q]
v_bem = [bem[k] for k in Q]
b1 = ax.bar(x - w, v_ref, w, label="Hulme multipole ref (R1, 144-term)", color="#2b6cb0")
b2 = ax.bar(x, v_bem, w, label="TensorBEM panel BEM (1024 panels)", color="#e53e3e")
if cap:
    v_cap = [cap[k] for k in Q]
    b3 = ax.bar(x + w, v_cap, w, label="capytaine BEM (1600 panels, independent)", color="#38a169")
ax.set_xticks(x)
ax.set_xticklabels(LABEL)
ax.set_ylabel("non-dimensional coefficient")
ax.set_title("Floating hemisphere, ka = 1.0: BEM vs Hulme (1982) multipole reference\n"
             "(A,B scaled by rho*nabla / rho*omega*nabla; forces by rho*g*A*a^2)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for bars in (b1, b2) + ((b3,) if cap else ()):
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6)
fig.tight_layout()
fig.savefig(HERE / "fig_comparison.png", dpi=130)
plt.close(fig)

# --- Figure 2: per-quantity relative error vs 2% gate -----------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
err = [per[k]["rel_error"] * 100.0 for k in Q]
colors = ["#e53e3e" if abs(e) > 2.0 else "#38a169" for e in err]
bars = ax.bar(x, err, color=colors)
ax.axhline(2.0, color="k", ls="--", lw=1, label="predeclared gate: 2 %")
ax.axhline(-2.0, color="k", ls="--", lw=1)
ax.axhline(0.0, color="grey", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(LABEL)
ax.set_ylabel("relative error vs reference (%)")
ax.set_title("Per-quantity relative error, ka = 1.0 (green = within 2 % gate)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for b, e in zip(bars, err):
    ax.annotate(f"{e:+.2f} %", (b.get_x() + b.get_width() / 2, e),
                textcoords="offset points", xytext=(0, 2 if e >= 0 else -10),
                ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_error.png", dpi=130)
plt.close(fig)
print("figures written")
