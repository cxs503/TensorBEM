"""Generate report figures for m33688 R2 re-review of BEM-HYDROELASTIC-PANEL-ADDED-MASS.

All numbers injected from results.json (rerun) and the independent verification JSON.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

res = json.load(open(os.path.join(HERE, "results.json")))
iv = json.load(open("/tmp/m33688_independent_verify.json"))
bem = res["bem_by_level"]
cf = res["closed_form"]
A_ref = cf["ref_uniform_added_mass_kg"]

levels = ["8x5", "16x10", "32x20"]
A_bem = [bem[k]["uniform_added_mass_kg"] for k in levels]
err = [bem[k]["rel_error"] for k in levels]
n_panels = [bem[k]["n_panels"] for k in levels]
# panel size in y (b/ny)
hy = [0.6 / int(k.split("x")[1]) for k in levels]

# ---- Fig 1: added mass convergence -----------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(n_panels, A_bem, "o-", color="#1f77b4", lw=2, ms=8,
        label="TensorBEM Galerkin BEM (rerun m33688)")
ax.axhline(A_ref, color="crimson", ls="--", lw=2,
           label=f"closed form  A = {A_ref:.5f} kg")
for x, y, e in zip(n_panels, A_bem, err):
    ax.annotate(f"{y:.3f}\n({e*100:.4f}%)", (x, y), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=8)
ax.set_xlabel("number of panels")
ax.set_ylabel("uniform piston-mode added mass (kg)")
ax.set_title("Baffled rectangular panel — uniform-mode added mass vs mesh")
ax.set_xscale("log")
ax.set_ylim(221.80, 221.95)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m33688_added_mass_convergence.png"), dpi=100)
plt.close(fig)

# ---- Fig 2: relative error log-log -----------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(hy, err, "o-", color="#1f77b4", lw=2, ms=8, label="BEM rel. error")
# O(h^2) reference slope
h0 = hy[0]
ax.loglog([h0, h0 / 4], [err[0], err[0] / 16], "k:", lw=1.5, label="O(h$^2$) slope")
ax.axhline(0.01, color="crimson", ls="--", lw=1.5, label="tolerance 1%")
ax.set_xlabel("panel size  h$_y$ = b/n$_y$  (m)")
ax.set_ylabel("relative error of added mass")
ax.set_title("Mesh convergence of the uniform-mode added mass")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m33688_rel_error_convergence.png"), dpi=100)
plt.close(fig)

# ---- Fig 3: independent reference verification ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
# left: A_rect from 3 independent methods vs spec
ax = axes[0]
methods = [
    ("spec (task)", A_ref, "crimson"),
    ("smooth 2-D GL\n(u=s$^2$,v=t$^2$)", iv["A_rect_kg_smooth2d"], "#1f77b4"),
    ("4-D Monte Carlo", iv["A_rect_kg_mc4d"], "#2ca02c"),
    ("TensorBEM closed form", cf["uniform_added_mass_exact_kg"], "#ff7f0e"),
]
ypos = np.arange(len(methods))[::-1]
for (name, val, c), y in zip(methods, ypos):
    ax.barh(y, val, color=c, alpha=0.85, height=0.6)
    ax.text(val + 0.05, y, f"{val:.6f}", va="center", fontsize=8)
ax.set_yticks(ypos)
ax.set_yticklabels([m[0] for m in methods], fontsize=8)
ax.set_xlabel("uniform added mass (kg)")
ax.set_title("A_rect: independent methods vs spec")
ax.set_xlim(221.85, 222.05)
ax.grid(alpha=0.3, axis="x")
# right: dry modes closed form vs independent FD
ax = axes[1]
modes = ["(1,1)", "(2,1)"]
closed = [iv["omega_11_closed"], iv["omega_21_closed"]]
fd = [iv["fd_omegas"][0], iv["fd_omegas"][1]]
spec = [iv["omega_11_spec"], iv["omega_21_spec"]]
x = np.arange(len(modes))
w = 0.27
ax.bar(x - w, closed, w, label="closed form", color="#1f77b4")
ax.bar(x, fd, w, label="independent FD (h=0.0125)", color="#2ca02c")
ax.bar(x + w, spec, w, label="spec", color="crimson", alpha=0.5)
for i in range(len(modes)):
    ax.text(x[i] - w, closed[i] + 8, f"{closed[i]:.1f}", ha="center", fontsize=7)
    ax.text(x[i], fd[i] + 8, f"{fd[i]:.1f}", ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([f"mode {m}" for m in modes])
ax.set_ylabel("dry angular frequency (rad/s)")
ax.set_title("Dry modal frequencies: closed form vs independent FD")
ax.set_ylim(0, 1200)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "m33688_ref_verification.png"), dpi=100)
plt.close(fig)

print("figures written to", FIG)
for f in sorted(os.listdir(FIG)):
    if f.startswith("m33688"):
        print("  ", f, os.path.getsize(os.path.join(FIG, f)), "bytes")
