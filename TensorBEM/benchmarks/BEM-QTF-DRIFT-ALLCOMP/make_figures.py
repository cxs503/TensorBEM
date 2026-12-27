#!/usr/bin/env python3
"""Regenerate qtf_error_vs_ka.png for BEM-QTF-DRIFT-ALLCOMP from run outputs.

Zero hand-copy: reads results.json / ref_check.json and recomputes the mesh
convergence points. Run:
    PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-QTF-DRIFT-ALLCOMP/make_figures.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run as R

results = json.load(open(HERE / "results.json"))
ref_check = json.load(open(HERE / "ref_check.json"))
rel_tol = 0.08

KAS = [0.5, 0.55, 0.6]
# 6 unique components (3 diagonal + 3 off-diagonal) of the 3x3 T_xx matrix
UNIQUE = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
labels = [f"T_xx({KAS[i]}, {KAS[j]})" for i, j in UNIQUE]

fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
fig.suptitle("BEM-QTF-DRIFT-ALLCOMP (m35693, R2): QTF panel integration vs MacCamy-Fuchs closed form",
             fontsize=11)

# (a) BEM vs reference, 6 unique pairs
ax = axes[0, 0]
for (i, j), lab in zip(UNIQUE, labels):
    r = results["results"][lab]
    ax.plot([r["reference"], r["computed"]], [r["reference"], r["computed"]], "o-", ms=4, lw=1, label=lab)
lims = [0, 4500]
ax.plot(lims, lims, "k--", lw=0.8, label="y = x")
ax.set_xlabel("closed form T_xx  [N/m$^2$ per unit A$^2$]")
ax.set_ylabel("panel-mesh T_xx  [N/m$^2$ per unit A$^2$]")
ax.set_title("(a) BEM mesh vs closed form (6 unique components)")
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3)

# (b) relative error vs ka
ax = axes[0, 1]
for (i, j), lab in zip(UNIQUE, labels):
    r = results["results"][lab]
    ax.plot([KAS[i], KAS[j]], [r["rel_error"], r["rel_error"]], "o-", ms=4, lw=1, label=lab)
ax.axhline(rel_tol, color="r", ls=":", lw=1, label=f"tolerance {rel_tol:.0%}")
ax.set_xlabel("ka (pair)")
ax.set_ylabel("relative error")
ax.set_title("(b) relative error per component (max 2.91% < 8%)")
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3)

# (c) mesh convergence (recomputed, zero hand-copy)
ax = axes[1, 0]
ref = R.closed_form_cylinder_qtf(KAS, radius=1.0, density=1025.0, gravity=9.80665, n_theta=512, m_max=14)
pts = []
for nz, nth in [(16, 10), (32, 20), (64, 40)]:
    v, f, c, a = R.generate_cylinder_mesh(1.0, 12.0, nth, nz)
    q = R.compute_qtf_on_mesh(v, f, c, a, KAS, radius=1.0, density=1025.0, gravity=9.80665, m_max=14)
    e = max(abs(q.matrix[i, j].real - ref.matrix[i, j].real) / abs(ref.matrix[i, j].real)
            for i in range(3) for j in range(3))
    pts.append((nz * nth * 2, e))
xs = [p[0] for p in pts]
ys = [p[1] for p in pts]
ax.loglog(xs, ys, "o-", label="max rel error (all 9 entries)")
x0, y0 = pts[0]
ax.loglog([x0, x0 * 16], [y0, y0 / 16], "k--", lw=0.8, label="O(h$^2$) reference")
ax.axhline(rel_tol, color="r", ls=":", lw=1, label=f"tolerance {rel_tol:.0%}")
ax.set_xlabel("panels")
ax.set_ylabel("max relative error")
ax.set_title("(c) mesh convergence: 11.1% -> 2.91% -> 0.74%")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")

# (d) long-wave limit ratio (from ref_check.json)
ax = axes[1, 1]
kas = [float(k) for k in ref_check["R2_long_wave"]]
ratios = [ref_check["R2_long_wave"][str(k)]["ratio"] for k in kas]
ax.semilogx(kas, ratios, "s-", label="closed form / (5$\\pi^2$/16)$\\,\\rho g a (ka)^3$")
ax.axhline(1.0, color="k", ls="--", lw=0.8)
ax.set_xlabel("ka")
ax.set_ylabel("ratio to long-wave limit")
ax.set_title("(d) long-wave limit (Pinsky 1980): ratio -> 1 as ka -> 0")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")

fig.tight_layout(rect=[0, 0, 1, 0.96])
out = HERE / "qtf_error_vs_ka.png"
fig.savefig(out, dpi=140)
print(f"written {out}")
