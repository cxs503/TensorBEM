#!/usr/bin/env python3
"""Figures for BEM-HULME-HEMISPHERE-MIDKA (reads results.json, zero hand-copy).

Outputs figures/fig1_ref_vs_got.png and figures/fig2_convergence.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
spec = json.loads((HERE / "case.json").read_text())
ref_full = {float(k): v for k, v in spec["ref_full"].items()}
got = {float(k): v for k, v in res["got"].items()}
rel = {float(k): v for k, v in res["rel_error"].items()}
kas = sorted(got)
Q = ("A11", "B11", "A33", "B33", "Fx", "Fz")
TOL = 0.05

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, q in zip(axes.ravel(), Q):
    ref = [ref_full[k][q] for k in kas]
    g = [got[k][q] for k in kas]
    ax.plot(kas, ref, "o-", color="tab:blue", label="Hulme (1982) ref (144 terms)")
    ax.plot(kas, g, "s--", color="tab:red", label="TensorBEM 1024-panel BEM")
    ax.set_title(f"{q} (dimensionless)")
    ax.set_xlabel("ka")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
axes[0, 0].set_ylabel("value")
fig.suptitle("BEM-HULME-HEMISPHERE-MIDKA: radiation + head-on diffraction vs Hulme (1982)")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "figures" / "fig1_ref_vs_got.png", dpi=100)
plt.close(fig)

# fig 2: relative error per quantity/ka + convergence ladder
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(kas))
w = 0.13
for i, q in enumerate(Q):
    errs = [abs(rel[k][q]) * 100 for k in kas]
    ax1.bar(x + (i - 2.5) * w, errs, width=w, label=q)
ax1.axhline(TOL * 100, color="k", ls=":", lw=1.5, label="5% gate")
ax1.set_xticks(x)
ax1.set_xticklabels([f"{k:g}" for k in kas])
ax1.set_xlabel("ka")
ax1.set_ylabel("|rel error| [%]")
ax1.set_title("Per-quantity relative error (1024 panels)")
ax1.grid(alpha=0.3, axis="y")
ax1.legend(fontsize=8, ncol=2)

conv = res["convergence"]
coarse_rows = [r for r in res["rows"] if r["kind"] == "coarse"]
case_rows = [r for r in res["rows"] if r["kind"] == "case"]
ckas = sorted(r["ka"] for r in coarse_rows)
cmax = [max(abs(r[f"{q}_dimless"] - ref_full[r["ka"]][q]) / abs(ref_full[r["ka"]][q])
            for q in Q) * 100 for r in coarse_rows]
kmax = [max(abs(r[f"{q}_dimless"] - ref_full[r["ka"]][q]) / abs(ref_full[r["ka"]][q])
            for q in Q) * 100 for r in case_rows if r["ka"] in ckas]
xx = np.arange(len(ckas))
ax2.bar(xx - 0.2, cmax, width=0.4, label="256 panels (coarse)", color="tab:orange")
ax2.bar(xx + 0.2, kmax, width=0.4, label="1024 panels (case)", color="tab:green")
ax2.axhline(TOL * 100, color="k", ls=":", lw=1.5, label="5% gate")
ax2.set_xticks(xx)
ax2.set_xticklabels([f"{k:g}" for k in ckas])
ax2.set_xlabel("ka")
ax2.set_ylabel("band-max |rel error| [%]")
ax2.set_title("Mesh convergence (256 -> 1024 panels)")
ax2.grid(alpha=0.3, axis="y")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig2_convergence.png", dpi=100)
plt.close(fig)
print("figures written to", HERE / "figures")
