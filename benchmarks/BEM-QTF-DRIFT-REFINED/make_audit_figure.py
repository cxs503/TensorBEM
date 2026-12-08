#!/usr/bin/env python3
"""BEM-QTF-DRIFT-REFINED (m30833 audit): convergence + comparison figure.

Independent-review figure: per-pair |T_xx| relative error vs mesh level
(coarse/medium/r2a, all verified on the control plane numpy 2.4.6) and
BEM vs MacCamy-Fuchs closed-form |T_xx|.  Numbers are injected from the
audit rerun results (zero hand-copy).
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
AUDIT = json.loads((HERE / "audit.json").read_text())

levels = ["coarse", "medium", "r2a"]
labels = {
    "coarse": "coarse (16×10, 336)",
    "medium": "medium (24×14, 696)",
    "r2a": "r2a (32×10, 672)",
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# --- left: per-pair relative error vs 10% gate, one bar per level ---
ax = axes[0]
x = np.arange(len(levels))
w = 0.22
for k, key in enumerate(["diag", "offdiag"]):
    vals = []
    for lv in levels:
        pairs = AUDIT["rerun_got"][lv]["pairs"]
        errs = [p["abs_error"] * 100 for p in pairs if (p["diagonal"] if key == "diag" else not p["diagonal"])]
        vals.append(max(errs))
    ax.bar(x + (k - 0.5) * w, vals, w, label=f"{key} max", color=["tab:blue", "tab:orange"][k])
for lv, xx in zip(levels, x):
    worst = AUDIT["rerun_got"][lv]["worst"] * 100
    ax.text(xx, worst + 0.4, f"worst {worst:.2f}%", ha="center", fontsize=8)
ax.axhline(10, color="k", ls="--", lw=1, label="rel_tol = 10%")
ax.set_xticks(x)
ax.set_xticklabels([labels[l] for l in levels], fontsize=9)
ax.set_ylabel("|T_xx| relative error (%)")
ax.set_title("BEM-QTF-DRIFT-REFINED · independent audit (m30833)\nvs MacCamy-Fuchs closed form")
ax.legend(fontsize=8)

# --- right: BEM vs closed-form |T_xx| for the off-diagonal pair (0,1) ---
ax = axes[1]
bem = [AUDIT["rerun_got"][l]["pairs"][1]["bem_abs"] for l in levels]
ref = [AUDIT["rerun_got"][l]["pairs"][1]["ref_abs"] for l in levels]
xx = np.arange(len(levels))
w2 = 0.35
ax.bar(xx - w2 / 2, bem, w2, label="BEM (panel)", color="tab:blue")
ax.bar(xx + w2 / 2, ref, w2, label="Closed form (MacCamy-Fuchs)", color="tab:orange")
for i, (b, r) in enumerate(zip(bem, ref)):
    ax.text(i - w2 / 2, b * 1.01, f"{b:.0f}", ha="center", fontsize=8)
    ax.text(i + w2 / 2, r * 1.01, f"{r:.0f}", ha="center", fontsize=8)
ax.set_xticks(xx)
ax.set_xticklabels([labels[l] for l in levels], fontsize=9)
ax.set_ylabel("|T_xx(ka=0.5, ka=0.55)| (N/m²)")
ax.set_title("Off-diagonal |T_xx| · BEM vs closed form\n(per unit wave amplitude²)")
ax.legend(fontsize=8)

fig.tight_layout()
out = HERE / "audit_convergence_figure.png"
fig.savefig(out, dpi=140)
print(f"wrote {out}")
