"""Figures for benchmark BEM-HYDROELASTIC-PANEL-ADDED-MASS.

Reads results.json (zero hand-copied numbers) and writes:
  figures/added_mass_convergence.png  - uniform added mass vs mesh level
  figures/rel_error_convergence.png   - log-log relative error vs h
"""
from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")


def main() -> None:
    os.makedirs(FIGDIR, exist_ok=True)
    res = json.load(open(os.path.join(HERE, "results.json")))
    refA = res["closed_form"]["ref_uniform_added_mass_kg"]
    levels = list(res["bem_by_level"].keys())
    A = [res["bem_by_level"][k]["uniform_added_mass_kg"] for k in levels]
    err = [res["bem_by_level"][k]["rel_error"] for k in levels]
    h = [res["params"]["length_m"] / res["bem_by_level"][k]["nx"] for k in levels]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(levels, A, "o-", label="TensorBEM Galerkin BEM")
    ax.axhline(refA, color="k", ls="--", label=f"closed form {refA:.4f} kg")
    ax.set_xlabel("panel grid")
    ax.set_ylabel("uniform-mode added mass (kg)")
    ax.set_title("Baffled rectangular panel: uniform added mass vs mesh")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "added_mass_convergence.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.loglog(h, err, "s-", label="relative error vs closed form")
    ax.axhline(res["tolerance_rel_tol"], color="r", ls=":", label="tolerance 1%")
    ax.set_xlabel("panel size h (m)")
    ax.set_ylabel("relative error")
    ax.set_title("Convergence of Galerkin BEM uniform added mass")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "rel_error_convergence.png"), dpi=150)
    plt.close(fig)
    print("figures written to", FIGDIR)


if __name__ == "__main__":
    main()
