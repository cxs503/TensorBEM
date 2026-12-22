#!/usr/bin/env python3
"""Generate the benchmark comparison figure from results.json (no hand-typed numbers)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
got, ref, err = res["got"], res["ref"], res["rel_error"]
chk = res["checks"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

# (a) dGM comparison
ax = axes[0]
labels = ["dGM_T", "dGM_L"]
x = range(len(labels))
w = 0.35
ax.bar([i - w/2 for i in x], [ref[k] for k in labels], w, label="closed-form ref")
ax.bar([i + w/2 for i in x], [got[k] for k in labels], w, label="TensorBEM tank_free_surface")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylabel("GM reduction [m]"); ax.set_title("(a) Free-surface GM reduction")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

# (b) dC comparison
ax = axes[1]
labels = ["dC44", "dC55"]
x = range(len(labels))
ax.bar([i - w/2 for i in x], [ref[k] / 1e6 for k in labels], w, label="closed-form ref")
ax.bar([i + w/2 for i in x], [got[k] / 1e6 for k in labels], w, label="TensorBEM tank_free_surface")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylabel("restoring correction [MN*m/rad]"); ax.set_title("(b) Restoring matrix correction")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

# (c) intact vs slack GM and relative error annotation
ax = axes[2]
gm_int = [chk["box_intact_GM_T_m"], chk["box_intact_GM_L_m"]]
gm_slk = [chk["box_slack_GM_T_m"], chk["box_slack_GM_L_m"]]
labels = ["GM_T", "GM_L"]
x = range(len(labels))
ax.bar([i - w/2 for i in x], gm_int, w, label="intact")
ax.bar([i + w/2 for i in x], gm_slk, w, label="with slack tank")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylabel("GM [m]"); ax.set_title("(c) Box barge GM before/after correction")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
ax.text(0.03, 0.96, f"max rel. error = {res['worst_rel_error']:.2e}\ngate = {res['tolerance']['rel_tol']:.0e}",
        transform=ax.transAxes, va="top", fontsize=8)

fig.suptitle("BEM-TANK-FREE-SURFACE-CORRECTION: ref vs got (rect. tank 10 m x 6 m, nabla=1800 m3)")
fig.tight_layout()
out = HERE / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "comparison.png", dpi=150)
print(out / "comparison.png")
