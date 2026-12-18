#!/usr/bin/env python3
"""Generate report figures for BEM-FD-MF-MOMENT (m32842) from results.json."""
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
rows = res["rows"]
conv = res["convergence"]

# --- Figure 1: |M_z| ref vs got per depth + relative error -----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
labels = [f"h/a={r['depth_over_a']:.0f}" for r in rows]
ref = [r["M_z_ref_abs_Nm"] for r in rows]
got = [r["M_z_abs_Nm"] for r in rows]
x = np.arange(len(rows))
w = 0.38
ax1.bar(x - w / 2, ref, w, label="closed form (MacCamy-Fuchs)", color="#4878a8")
ax1.bar(x + w / 2, got, w, label="BEM 128 panels", color="#d95f02")
for i, (rv, gv) in enumerate(zip(ref, got)):
    ax1.text(i - w / 2, rv * 1.01, f"{rv:.0f}", ha="center", fontsize=8)
    ax1.text(i + w / 2, gv * 1.01, f"{gv:.0f}", ha="center", fontsize=8)
ax1.set_yscale("log")
ax1.set_ylabel("|M_z| (N*m, log scale)")
ax1.set_xticks(x, labels)
ax1.set_title("Seabed overturning moment, ka=1, a=1 m")
ax1.legend(fontsize=8)

err = [r["M_z_rel_error"] * 100 for r in rows]
bars = ax2.bar(x, err, 0.5, color="#1a9850")
ax2.axhline(5.0, color="r", ls="--", lw=1, label="tolerance 5%")
for i, e in enumerate(err):
    ax2.text(i, e * 1.15, f"{e:.4f}%", ha="center", fontsize=8)
ax2.set_yscale("log")
ax2.set_ylim(1e-4, 10)
ax2.set_ylabel("relative error (%)")
ax2.set_xticks(x, labels)
ax2.set_title("|M_z| relative error vs closed form")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_mz_ref_vs_got.png", dpi=140)
plt.close(fig)

# --- Figure 2: mesh convergence -------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.4))
panels = [c["panels"] for c in conv]
em = [c["M_z_rel_error"] for c in conv]
ef = [c["F_x_rel_error"] for c in conv]
ax.loglog(panels, em, "o-", color="#d95f02", label="|M_z| rel. error")
ax.loglog(panels, ef, "s--", color="#4878a8", label="|F_x| rel. error")
p2 = np.array([16, 128])
ax.loglog(p2, [em[0], em[0] * (16 / 128) ** 2], "k:", lw=1,
         label="O(h$^2$) reference")
ax.set_xlabel("panel count")
ax.set_ylabel("relative error")
ax.set_title("Mesh convergence, h/a=1 (hardest case)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_convergence.png", dpi=140)
plt.close(fig)

out = {}
for name in ("fig_mz_ref_vs_got.png", "fig_convergence.png"):
    out[name] = base64.b64encode((HERE / name).read_bytes()).decode()
(HERE / "figs_b64.json").write_text(json.dumps(out))
print("figures written")
