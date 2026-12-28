#!/usr/bin/env python3
"""Figures for the translating-cylinder added-mass workload.

Reads ``result.json`` (never hand-copied numbers) and writes

* ``convergence.png``: (left) relative error vs panel count on log-log axes with
  reference slopes, (right) the two error components - solver vs closed form,
  and solver vs the exact inscribed-polygon reference - showing the chord
  deficit / panel error decomposition.

Usage::

    PYTHONPATH=src python3 benchmarks/cylinder_translating_added_mass/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_figures(result_path: Path = HERE / "result.json", output: Path | None = None) -> Path:
    document = json.loads(result_path.read_text(encoding="utf-8"))
    rows = document["convergence"]
    panels = np.array([row["panels"] for row in rows], dtype=float)
    error_closed = np.array([row["relative_error"] for row in rows], dtype=float)
    error_polygon = np.array([row["error_vs_inscribed_polygon"] for row in rows], dtype=float)
    closed_form = document["reference"]["added_mass_per_unit_span"]

    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    left.loglog(panels, error_closed, "o-", label="vs closed form rho*pi*a^2")
    left.loglog(panels, error_polygon, "s--", label="vs inscribed-polygon reference")
    left.axhline(document["params"]["tolerance"], color="crimson", linestyle=":", label="criterion 1%")
    guide_panels = np.array([panels[0], panels[-1]])
    anchor = error_closed[0]
    for slope, style in ((2.0, "-."), (3.0, "--")):
        left.loglog(
            guide_panels,
            anchor * (guide_panels / guide_panels[0]) ** (-slope),
            color="gray",
            linestyle=style,
            linewidth=0.8,
            label=f"slope n^-{int(slope)}",
        )
    left.set_xlabel("panels n")
    left.set_ylabel("relative error")
    left.set_title("Discretisation error vs panel count")
    left.grid(True, which="both", alpha=0.3)
    left.legend(fontsize=7)

    added_mass = np.array([row["added_mass_per_unit_span"] for row in rows], dtype=float)
    polygon_ref = np.array([row["inscribed_polygon_reference"] for row in rows], dtype=float)
    right.semilogx(panels, (added_mass / closed_form - 1.0) * 1e3, "o-", label="BEM solve")
    right.semilogx(
        panels, (polygon_ref / closed_form - 1.0) * 1e3, "s--", label="inscribed polygon exact"
    )
    right.axhline(0.0, color="black", linewidth=0.8)
    right.set_xlabel("panels n")
    right.set_ylabel("(m_a / (rho*pi*a^2) - 1) x 1e3")
    right.set_title("Geometry chord deficit vs panel solve")
    right.grid(True, which="both", alpha=0.3)
    right.legend(fontsize=8)

    figure.suptitle("Translating cylinder added mass: convergence and error decomposition", fontsize=10)
    figure.tight_layout()
    target = output or (HERE / "convergence.png")
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return target


if __name__ == "__main__":
    print(make_figures())
