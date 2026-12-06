#!/usr/bin/env python3
"""Generate the report figures for BEM-SPHERE-SHELL-ELEC (m30402).

Figures
-------
``fig_potential_profile.png``
    Mid-gap potential ``V(r)`` for ``a < r < b``: Dirichlet BEM on exact
    spherical panels (subdivision 3, 1280 panels/surface) against the
    textbook closed form ``V(r) = V0*a*(b/r - 1)/(b - a)``.
``fig_convergence.png``
    Relative error of ``V(r=1.5)``, ``C`` and ``E_r(a)`` versus panels per
    surface for the legacy *flat* panels (O(h**2) faceting error) and the
    m30402 *spherical* panels (quadrature floor).

Usage::

    python benchmarks/BEM-SPHERE-SHELL-ELEC/make_figures.py \
        --sph /tmp/study/sph_123.json --sph4 /tmp/study/sph4.json \
        --flat /tmp/study/flat_123.json --flat4 /tmp/study/flat4.json \
        --outdir benchmarks/BEM-SPHERE-SHELL-ELEC

The study JSONs are produced by ``run.py --subdivisions ...``; a missing
file simply omits that level (the script is re-runnable as levels land).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run as bench  # noqa: E402
from tensorbem.geometry3d import icosphere  # noqa: E402


def _load_levels(path: str | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    with open(path) as handle:
        return json.load(handle)["levels"]


def potential_profile_figure(outdir: Path, a: float, b: float, V0: float) -> None:
    """BEM (spherical panels, sub=3) vs exact V(r) across the gap."""
    sub = 3
    inner = icosphere(sub, radius=a)
    outer = icosphere(sub, radius=b)
    _, sigma, _ = bench.solve_gap_single_layer_spherical(inner, outer, a, b, V0, 8)

    r_grid = np.linspace(a + 0.02, b - 0.02, 41)
    probes = np.column_stack([np.zeros_like(r_grid), np.zeros_like(r_grid), r_grid])
    v_bem = bench.evaluate_gap_potential_spherical(inner, outer, sigma, probes, a, b, 8)
    v_exact = np.array([bench.exact_potential(r, a, b, V0) for r in r_grid])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.2, 6.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax1.plot(r_grid, v_exact, "-", color="tab:blue", lw=2.0,
             label="exact $V_0 a (b/r - 1)/(b-a)$")
    ax1.plot(r_grid, v_bem, "o", ms=4.5, color="tab:red", mfc="none",
             label="Dirichlet BEM, spherical panels (1280/surface)")
    ax1.set_ylabel("potential $V(r)$ [V]")
    ax1.set_title(
        "Concentric spherical shell, $a=1$ m, $b=2$ m, $V_0=1$ V\n"
        "3-D Laplace Dirichlet BEM vs textbook closed form (m30402)"
    )
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(alpha=0.3)

    rel = (v_bem - v_exact) / v_exact
    ax2.semilogy(r_grid, np.maximum(np.abs(rel), 1e-12), "-", color="tab:red", lw=1.5)
    ax2.axhline(0.01, color="k", ls="--", lw=1.0, label="1% tolerance")
    ax2.set_xlabel("radius $r$ [m]")
    ax2.set_ylabel("|$\\Delta V$| / $V$")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(outdir / "fig_potential_profile.png", dpi=100)
    plt.close(fig)


def convergence_figure(
    outdir: Path,
    sph: list[dict],
    flat: list[dict],
) -> None:
    """Error vs panels/surface: flat (O(h^2) faceting) vs spherical (floor)."""
    quantities = (("V_mid", "V(r=1.5 m)"), ("C", "C"), ("E_r_a", "E_r(a)"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, (key, label) in zip(axes, quantities):
        for levels, color, marker, name in (
            (flat, "tab:gray", "s", "flat panels (legacy)"),
            (sph, "tab:red", "o", "spherical panels (m30402)"),
        ):
            if not levels:
                continue
            n = [lv["panels_per_surface"]["inner"] for lv in levels]
            err = [lv["rel_error_percent"][key] for lv in levels]
            ax.loglog(n, err, marker=marker, ls="-", color=color, lw=1.5,
                      ms=6, label=name)
        ax.axhline(1.0, color="k", ls="--", lw=1.0)
        ax.set_xlabel("panels per surface")
        ax.set_ylabel(f"rel. error of {label} [%]")
        ax.set_title(label)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "BEM-SPHERE-SHELL-ELEC: flat vs spherical panels "
        "(dashed line = 1% tolerance)", y=1.02
    )
    fig.tight_layout()
    fig.savefig(outdir / "fig_convergence.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sph", default=None, help="spherical study JSON (sub 1..3)")
    parser.add_argument("--sph4", default=None, help="spherical sub=4 JSON")
    parser.add_argument("--flat", default=None, help="flat study JSON (sub 1..3)")
    parser.add_argument("--flat4", default=None, help="flat sub=4 JSON")
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sph = _load_levels(args.sph) + _load_levels(args.sph4)
    flat = _load_levels(args.flat) + _load_levels(args.flat4)
    sph.sort(key=lambda lv: lv["subdivision"])
    flat.sort(key=lambda lv: lv["subdivision"])

    potential_profile_figure(outdir, 1.0, 2.0, 1.0)
    convergence_figure(outdir, sph, flat)
    print(f"figures written to {outdir} (spherical levels: {len(sph)}, flat levels: {len(flat)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
