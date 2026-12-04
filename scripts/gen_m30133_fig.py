#!/usr/bin/env python3
"""Generate the review figure for m30133 (BEM-WAVE-FLUME independent review)."""
import json
import math
import base64
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/root/tp-agent/work/m30133")
study = json.load(open(ROOT / "docs/wave_flume_wavemaker/study.json"))

def closed(kind, kh):
    s = math.sinh(kh)
    den = 2 * kh + math.sinh(2 * kh)
    if kind == "piston":
        return 4 * s * s / den
    return 4 * s * (s + (1 - math.cosh(kh)) / kh) / den

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
khs = sorted({r["kh"] for r in study["transfer"]})
for kind, marker in (("piston", "o"), ("flap", "s")):
    rows = [r for r in study["transfer"] if r["kind"] == kind]
    analytic = [closed(kind, kh) for kh in khs]
    axes[0].plot(khs, analytic, "-", label=f"{kind} (Biesel-Havelock closed form)")
    for p in (8, 64):
        sub = [r for r in rows if r["panels"] == p]
        axes[0].plot([r["kh"] for r in sub], [r["transfer_bem"] for r in sub],
                     marker, markersize=5, alpha=0.85, label=f"{kind} BEM {p} panels")
    # error vs closed form (independent recomputation)
    err = [abs(r["transfer_bem"] - closed(kind, r["kh"])) / closed(kind, r["kh"])
           for r in rows if r["kh"] == max(khs)]
    axes[1].semilogy([r["panels"] for r in rows if r["kh"] == max(khs)], err,
                     marker + "-", label=f"{kind}, kh={max(khs):g}")
axes[0].set_xlabel("kh"); axes[0].set_ylabel("H / S")
axes[0].set_title("Wavemaker transfer function (BEM vs closed form)")
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
axes[1].set_xlabel("panels"); axes[1].set_ylabel("rel. error vs closed form")
axes[1].set_title("Panel convergence (independent recomputation)")
axes[1].grid(alpha=0.3, which="both"); axes[1].legend(fontsize=7)
fig.tight_layout()
out = ROOT / "artifacts" / "m30133_review_fig.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(f"wrote {out}")
print(f"base64_len={len(base64.b64encode(out.read_bytes()))}")
