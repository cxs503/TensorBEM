#!/usr/bin/env python3
"""Figures for benchmark BEM-QTF-DRIFT-OFFDIAG (all numbers from results.json)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent


def main() -> int:
    r = json.loads((HERE / "results.json").read_text())
    pairs = [f"{a},{b}" for a, b in r["params"]["ka_pairs"]]
    labels = [f"ka=({a}, {b})" for a, b in r["params"]["ka_pairs"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # (a) reference vs assembly
    ax = axes[0]
    refv = [r["ref"][k]["abs"] for k in pairs]
    gotv = [r["got"][k]["abs"] for k in pairs]
    x = range(len(pairs))
    ax.bar([i - 0.2 for i in x], refv, width=0.4, label="MacCamy-Fuchs closed form")
    ax.bar([i + 0.2 for i in x], gotv, width=0.4, label="mesh assembly (quadratic_qtf, nodal)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"$|T_{xx}|$   (m$^2$/s$^2$ per unit $\rho$, per $A_i A_j^*$)")
    ax.set_title("(a) Off-diagonal |T_xx|: closed form vs mesh")
    ax.legend(fontsize=8)
    for i, (rv, gv) in enumerate(zip(refv, gotv)):
        ax.text(i, max(rv, gv) * 1.02, f"{abs(gv - rv) / rv:.2%}", ha="center", fontsize=8)
    ax.set_ylim(0, max(refv) * 1.18)
    ax.grid(axis="y", alpha=0.3)

    # (b) mesh ladder convergence
    ax = axes[1]
    ladder = r["ladder"]
    cuts = sorted(ladder, key=lambda k: ladder[k]["diagnostics"]["panels"])
    panel_counts = [ladder[k]["diagnostics"]["panels"] for k in cuts]
    for key, label in zip(pairs, labels):
        ax.loglog(panel_counts, [ladder[k]["rel_error"][key] for k in cuts],
                  "o-", label=label)
    ax.axhline(r["tolerance"]["rel_tol"], color="k", ls="--", lw=1,
               label=f"rel_tol={r['tolerance']['rel_tol']:.0%}")
    ax.set_xlabel("panels")
    ax.set_ylabel("relative error of |T_xx|")
    ax.set_title("(b) Mesh ladder (n_theta=24/32/40, growth=1.35)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    # (c) sensitivity diagnostics: growth + depth + resolution stress
    ax = axes[2]
    sens = r["sensitivity"]
    gkeys = sorted(sens["growth"], key=float)
    worst_growth = [max(sens["growth"][k]["rel_error"].values()) for k in gkeys]
    dkeys = sorted(sens["depth"], key=float)
    worst_depth = [max(sens["depth"][k]["rel_error"].values()) for k in dkeys]
    rkeys = sorted(sens["resolution"], key=lambda k: sens["resolution"][k]["diagnostics"]["panels"])
    worst_res = [max(sens["resolution"][k]["rel_error"].values()) for k in rkeys]
    ax.semilogy([float(k) for k in gkeys], worst_growth, "o-", label="growth sweep (n_z=24)")
    ax.semilogy([float(k) / 8.0 for k in dkeys], worst_depth, "s--",
                label="depth sweep (D/8a, n_theta=40)")
    ax.semilogy(range(1, len(rkeys) + 1), worst_res, "^:", label="resolution stress")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["1", "2", "3", "4"])
    ax.set_xlabel("growth  /  D/8a  /  stress index")
    ax.set_ylabel("worst-pair relative error")
    ax.set_title("(c) Sensitivity diagnostics (verdict uses graded config only)")
    ax.axhline(r["tolerance"]["rel_tol"], color="k", ls="--", lw=1)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    out = HERE / "qtf_offdiag_verification.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
