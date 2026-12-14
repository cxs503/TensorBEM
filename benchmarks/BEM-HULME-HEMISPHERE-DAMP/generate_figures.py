#!/usr/bin/env python3
"""Generate comparison figures for BEM-HULME-HEMISPHERE-DAMP.

Figure 1: dimensionless radiation damping B11 (surge) and B33 (heave) vs ka --
BEM points (1024 panels) against the Hulme (1982) multipole reference curve.
Figure 2: relative error of B11/B33 vs ka with the 5% tolerance band.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if not TENSORBEM_SRC.exists():
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")
sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.analytic import hulme_hemisphere_radiation

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
EXACT_NABLA = 2.0 * math.pi * RADIUS**3 / 3.0
REL_TOL = 0.05


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json") as f:
        rows = json.load(f)

    ka_bem = [r["ka"] for r in rows]
    B11_bem = [r["B11_dimless"] for r in rows]
    B33_bem = [r["B33_dimless"] for r in rows]

    # Fine Hulme reference curve (n_terms=48, quad_order=128, the task config)
    ka_fine = np.linspace(0.05, 2.0, 200)
    B11_ref = []
    B33_ref = []
    for ka in ka_fine:
        ref = hulme_hemisphere_radiation(float(ka), n_terms=48, quad_order=128)
        B11_ref.append(ref.surge_damping_dimless)
        B33_ref.append(ref.heave_damping_dimless)

    # --- Figure 1: damping vs ka, BEM vs Hulme ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(ka_fine, B11_ref, "b-", lw=2, label="Hulme (1982) B11")
    ax1.plot(ka_fine, B33_ref, "g-", lw=2, label="Hulme (1982) B33")
    ax1.plot(ka_bem, B11_bem, "bo", ms=9, label="BEM B11 (1024 panels)")
    ax1.plot(ka_bem, B33_bem, "g^", ms=9, label="BEM B33 (1024 panels)")
    ax1.set_xlabel("ka")
    ax1.set_ylabel("B / (rho * nabla * omega)")
    ax1.set_title("Floating-hemisphere radiation damping")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # --- Figure 2: relative error vs ka ---
    err_B11 = [abs(r["rel_error_B11"]) for r in rows]
    err_B33 = [abs(r["rel_error_B33"]) for r in rows]
    ax2.plot(ka_bem, err_B11, "bo-", ms=9, label="|err| B11")
    ax2.plot(ka_bem, err_B33, "g^-", ms=9, label="|err| B33")
    ax2.axhline(REL_TOL, color="r", ls="--", lw=1.5, label=f"tolerance {REL_TOL:.0%}")
    ax2.set_xlabel("ka")
    ax2.set_ylabel("relative error")
    ax2.set_title("BEM vs Hulme (1982) relative error")
    ax2.set_ylim(0, 0.06)
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig_path = out_dir / "damping_comparison.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Figure written to {fig_path}")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    main(out)
