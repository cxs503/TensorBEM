#!/usr/bin/env python3
"""Figure for the m28614 Hulme-hemisphere comparison report.

Panel (a): comparison curves -- BEM (case mesh, 1024 panels) vs the Hulme
(1982) semi-analytical reference for heave added mass A33, heave damping B33,
excitation |Fz| and the derived heave/surge RAO, all vs ka.
Panel (b): field cloud map -- the solved radiation potential |phi| on the
wetted hemisphere (surge j=1 and heave j=3) at ka=1.0, 256 panels, drawn from
the committed field_data.json (a real solve_radiation_3d run).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
COMPARE = ROOT / "benchmarks/hulme_hemisphere/comparison.json"
FIELD = ROOT / "benchmarks/verified/casepool_bem_hulme_hemisphere/field_data.json"


def main() -> None:
    comp = json.loads(COMPARE.read_text())
    cases = comp["cases"]
    kas = [e["ka"] for e in cases]

    fig = plt.figure(figsize=(11, 5.5))

    # --- (a) comparison curves -------------------------------------------
    ax = fig.add_subplot(2, 3, 1)
    ax.plot(kas, [e["added_mass"]["A33"]["ref"] for e in cases], "k-", lw=2,
            label="Hulme 1982 ref")
    ax.plot(kas, [e["added_mass"]["A33"]["bem"] for e in cases], "o", mfc="none",
            label="TensorBEM 1024 panels")
    ax.set_xlabel("ka"); ax.set_ylabel("A33 / (rho nabla)")
    ax.set_title("Heave added mass"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(kas, [e["damping"]["B33"]["ref"] for e in cases], "k-", lw=2,
            label="Hulme 1982 ref")
    ax.plot(kas, [e["damping"]["B33"]["bem"] for e in cases], "o", mfc="none",
            label="TensorBEM 1024 panels")
    ax.set_xlabel("ka"); ax.set_ylabel("B33 / (rho omega nabla)")
    ax.set_title("Heave radiation damping"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 3)
    ax.plot(kas, [e["excitation"]["Fz"]["ref"] for e in cases], "k-", lw=2,
            label="Hulme |Fz|")
    ax.plot(kas, [e["excitation"]["Fz"]["bem"] for e in cases], "o", mfc="none",
            label="TensorBEM |Fz|")
    ax.plot(kas, [e["excitation"]["Fx"]["ref"] for e in cases], "k--", lw=2,
            label="Hulme |Fx|")
    ax.plot(kas, [e["excitation"]["Fx"]["bem"] for e in cases], "s", mfc="none",
            label="TensorBEM |Fx|")
    ax.set_xlabel("ka"); ax.set_ylabel("|F| / (rho g A a^2)")
    ax.set_title("Wave excitation force"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 4)
    ax.plot(kas, [e["rao"]["heave"]["ref"] for e in cases], "k-", lw=2,
            label="Hulme-derived |z/A|")
    ax.plot(kas, [e["rao"]["heave"]["bem"] for e in cases], "o", mfc="none",
            label="TensorBEM |z/A|")
    ax.set_xlabel("ka"); ax.set_ylabel("|z/A|")
    ax.set_title("Heave motion RAO"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 5)
    ax.plot(kas, [e["rao"]["surge"]["ref"] for e in cases], "k-", lw=2,
            label="Hulme-derived |x/A|")
    ax.plot(kas, [e["rao"]["surge"]["bem"] for e in cases], "o", mfc="none",
            label="TensorBEM |x/A|")
    ax.set_xlabel("ka"); ax.set_ylabel("|x/A|")
    ax.set_title("Surge motion RAO"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 6)
    for q, lbl in (("added_mass", "A"), ("damping", "B"), ("rao", "RAO")):
        errs = []
        for e in cases:
            if q == "rao":
                errs.append(max(abs(e["rao"]["heave"]["rel_err"]),
                                abs(e["rao"]["surge"]["rel_err"])))
            else:
                errs.append(max(abs(v["rel_err"]) for v in e[q].values()))
        ax.plot(kas, errs, marker="o", ms=4, label=lbl)
    ax.axhline(0.15, color="r", ls="--", lw=1, label="15% gate")
    ax.set_xlabel("ka"); ax.set_ylabel("max |rel err|")
    ax.set_title("Worst relative error per quantity"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # --- (b) field cloud map ---------------------------------------------
    field = json.loads(FIELD.read_text())
    f0 = field["fields"][0]
    centres = np.asarray(f0["centres"])
    for col, (key, title) in enumerate((
        ("surge_abs", "|phi| surge (j=1), ka=1.0"),
        ("heave_abs", "|phi| heave (j=3), ka=1.0"),
        ("surge_phase", "arg phi surge (j=1), ka=1.0"),
    )):
        ax = fig.add_subplot(2, 3, col + 1, projection="3d")
        values = np.asarray(f0[key])
        if key.endswith("phase"):
            sc = ax.scatter(centres[:, 0], centres[:, 1], centres[:, 2],
                            c=values, cmap="twilight", s=6,
                            vmin=-math.pi, vmax=math.pi)
        else:
            sc = ax.scatter(centres[:, 0], centres[:, 1], centres[:, 2],
                            c=values, cmap="viridis", s=6)
        ax.set_title(title, fontsize=8)
        ax.set_box_aspect((1, 1, 0.55))
        ax.set_xlabel("x/a", fontsize=7)
        ax.set_ylabel("y/a", fontsize=7)
        ax.set_zlabel("z/a", fontsize=7)
        ax.tick_params(labelsize=6)

    fig.suptitle("CASE-BEM-HULME-HEMISPHERE (m28614): floating hemisphere "
                 "a=1 m, deep water -- BEM vs Hulme (1982)")
    fig.tight_layout()
    out = ROOT / "docs/m28614/hulme_comparison_figure.png"
    fig.savefig(out, dpi=45)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
