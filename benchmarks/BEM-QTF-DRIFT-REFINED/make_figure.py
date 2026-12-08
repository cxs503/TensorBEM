#!/usr/bin/env python3
"""BEM-QTF-DRIFT-REFINED: figure generator (error vs panel count + pair comparison).

Writes benchmarks/BEM-QTF-DRIFT-REFINED/qtf_error_figure.png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# --- left: per-pair relative error (bar) vs 10% gate ---
pairs = R["levels"][0]["pairs"]
labels = [f"({p['i']},{p['j']})\nka={p['ka_i']:.2f},{p['ka_j']:.2f}" for p in pairs]
errs = [p["abs_error"] * 100 for p in pairs]
colors = ["tab:green" if e <= 10 else "tab:red" for e in errs]
ax = axes[0]
ax.bar(labels, errs, color=colors)
ax.axhline(10, color="k", ls="--", lw=1, label="rel_tol = 10%")
ax.set_ylabel("|T_xx| relative error (%)")
ax.set_title("BEM-QTF-DRIFT-REFINED · coarse (16×10, 336 panels)\nvs MacCamy-Fuchs closed form")
ax.legend()
for i, e in enumerate(errs):
    ax.text(i, e + 0.3, f"{e:.2f}%", ha="center", fontsize=8)

# --- right: BEM vs closed-form |T_xx| (log scale) ---
ax = axes[1]
bem = [p["bem_abs"] for p in pairs]
ref = [p["ref_abs"] for p in pairs]
x = np.arange(len(pairs))
w = 0.35
ax.bar(x - w / 2, bem, w, label="BEM (panel)", color="tab:blue")
ax.bar(x + w / 2, ref, w, label="Closed form (MacCamy-Fuchs)", color="tab:orange")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("|T_xx| (N/m²)")
ax.set_title("BEM vs closed form · per unit wave amplitude²")
ax.legend()

fig.tight_layout()
out = HERE / "qtf_error_figure.png"
fig.savefig(out, dpi=140)
print(f"wrote {out}")
