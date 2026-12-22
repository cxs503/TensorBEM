#!/usr/bin/env python3
"""Generate figures for BEM-TWO-CYL-DIFF-MULTIPOLE from results.json.

Figures:
  fig_convergence.png  - relative error of the BEM surge phasors vs panel count
                         against the exact multiple-scattering reference.
  fig_forces.png       - complex-plane comparison of upstream/downstream force
                         phasors (reference vs BEM meshes) + modulus/phase.
  fig_field.png        - scattered+incident wave field |u(x, y)| from the exact
                         multiple-scattering solution between the two cylinders.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from reference import multiple_scattering_solution, field_on_grid  # noqa: E402

TOL = 0.08


def load(results_path: Path, verdict_path: Path):
    results = json.loads(results_path.read_text())
    verdict = json.loads(verdict_path.read_text())
    return results, verdict


def fig_convergence(results: dict, out: Path) -> None:
    meshes = sorted(results["meshes"], key=lambda m: m["panels_total"])
    panels = np.array([m["panels_total"] for m in meshes], dtype=float)
    up_complex = np.array([m["comparison"]["upstream"]["complex_rel_error"] for m in meshes])
    down_complex = np.array([m["comparison"]["downstream"]["complex_rel_error"] for m in meshes])
    up_mod = np.array([m["comparison"]["upstream"]["modulus_rel_error"] for m in meshes])
    down_mod = np.array([m["comparison"]["downstream"]["modulus_rel_error"] for m in meshes])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.loglog(panels, 100 * up_complex, "o-", label="upstream, complex")
    ax.loglog(panels, 100 * down_complex, "s-", label="downstream, complex")
    ax.loglog(panels, 100 * up_mod, "o--", alpha=0.7, label="upstream, |F|")
    ax.loglog(panels, 100 * down_mod, "s--", alpha=0.7, label="downstream, |F|")
    ax.axhline(100 * TOL, color="r", lw=1.2, ls=":", label=f"tolerance {TOL:.0%}")
    ax.set_xlabel("total panels (two cylinders)")
    ax.set_ylabel("relative error vs exact multiple scattering (%)")
    ax.set_title("Mesh convergence of BEM surge force")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    for p, m in zip(panels, meshes):
        ax.annotate(f"{m['n_theta']}x{m['n_levels']}", (p, 100 * m["comparison"]["worst_complex_rel_error"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    ax = axes[1]
    width = 0.35
    x = np.arange(len(panels))
    ax.bar(x - width / 2, 100 * up_mod, width, label="upstream |F|")
    ax.bar(x + width / 2, 100 * down_mod, width, label="downstream |F|")
    ax.bar(x - width / 2, 100 * up_complex, width * 0.45, color="k", alpha=0.5, label="upstream complex")
    ax.bar(x + width / 2, 100 * down_complex, width * 0.45, color="0.35", alpha=0.5, label="downstream complex")
    ax.axhline(100 * TOL, color="r", lw=1.2, ls=":", label=f"tolerance {TOL:.0%}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m['n_theta']}x{m['n_levels']}\n{m['panels_total']}p" for m in meshes])
    ax.set_ylabel("relative error (%)")
    ax.set_title("Error breakdown per mesh")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_forces(results: dict, verdict: dict, out: Path) -> None:
    meshes = sorted(results["meshes"], key=lambda m: m["panels_total"])
    finest = meshes[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ref_up = results["reference"]["upstream"]
    ref_dn = results["reference"]["downstream"]
    ax.plot([ref_up["real"]], [ref_up["imag"]], "k*", ms=16, label="reference upstream")
    ax.plot([ref_dn["real"]], [ref_dn["imag"]], "k*", ms=16, label="reference downstream")
    for m in meshes:
        for name, marker in (("upstream", "o"), ("downstream", "s")):
            got = m["comparison"][name]["got"]
            ax.plot([got["real"]], [got["imag"]], marker, ms=7, alpha=0.85,
                    label=f"{name} {m['n_theta']}x{m['n_levels']}")
            if m is finest:
                ref = m["comparison"][name]["ref"]
                ax.annotate("", xy=(ref["real"], ref["imag"]),
                            xytext=(got["real"], got["imag"]),
                            arrowprops=dict(arrowstyle="->", color="0.4", lw=1.0))
    ax.axhline(0, color="0.8", lw=0.6)
    ax.axvline(0, color="0.8", lw=0.6)
    ax.set_xlabel(r"Re$\,[F_x / (\rho g A a)]$")
    ax.set_ylabel(r"Im$\,[F_x / (\rho g A a)]$")
    ax.set_title("Force phasors: BEM (markers) vs exact (stars)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    labels = ["upstream |F|", "downstream |F|", "upstream phase", "downstream phase"]
    ref_vals = [ref_up["modulus"], ref_dn["modulus"],
                ref_up["phase_deg"], ref_dn["phase_deg"]]
    got_vals = [finest["comparison"]["upstream"]["got"]["modulus"],
                finest["comparison"]["downstream"]["got"]["modulus"],
                finest["comparison"]["upstream"]["got"]["phase_deg"],
                finest["comparison"]["downstream"]["got"]["phase_deg"]]
    x = np.arange(2)
    ax.bar(x - 0.18, ref_vals[:2], 0.36, label="exact |F|")
    ax.bar(x + 0.18, got_vals[:2], 0.36, label=f"BEM {finest['n_theta']}x{finest['n_levels']} |F|")
    ax.set_xticks(x)
    ax.set_xticklabels(["upstream", "downstream"])
    ax.set_ylabel(r"$|F_x| / (\rho g A a)$")
    ax.set_title("Force modulus: exact vs finest BEM")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for i, (r, g) in enumerate(zip(ref_vals[:2], got_vals[:2])):
        ax.text(i - 0.18, r + 0.05, f"{r:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, g + 0.05, f"{g:.3f}", ha="center", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, ref_vals[2:], "k*", ms=13, label="exact phase")
    ax2.plot(x, got_vals[2:], "o", ms=6, label="BEM phase")
    ax2.set_ylabel("phase (deg)")
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_field(results: dict, out: Path) -> None:
    params = results["params"]
    sol = multiple_scattering_solution(
        params["ka"], params["d_over_a"], terms=params["reference_terms"],
        radius=params["radius_m"], amplitude=params["amplitude_m"],
        density=params["density_kg_m3"], gravity=params["gravity_m_s2"],
    )
    a = params["radius_m"]
    d = params["d_over_a"] * a
    x = np.linspace(-4.5 * a, 4.5 * a, 361)
    y = np.linspace(-3.5 * a, 3.5 * a, 281)
    xx, yy = np.meshgrid(x, y)
    u = field_on_grid(xx, yy, sol)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax = axes[0]
    im = ax.pcolormesh(xx / a, yy / a, np.abs(u) / params["amplitude_m"],
                       shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"$|u|/A$  (free-surface elevation factor)")
    for cx in (-d / 2 / a, d / 2 / a):
        ax.add_patch(plt.Circle((cx, 0.0), 1.0, color="white", fill=True, ec="k", lw=1.2))
    ax.set_aspect("equal")
    ax.set_xlabel("x / a")
    ax.set_ylabel("y / a")
    ax.set_title("Exact multiple-scattering wave field |u|")
    ax.annotate("upstream", xy=(-d / 2 / a, 0), xytext=(-d / 2 / a, 1.6),
                ha="center", fontsize=8)
    ax.annotate("downstream", xy=(d / 2 / a, 0), xytext=(d / 2 / a, 1.6),
                ha="center", fontsize=8)
    ax.annotate("incident wave  +x  →", xy=(0.0, -2.9), ha="center", fontsize=9)

    ax = axes[1]
    lvl = np.linspace(0, float(np.nanmax(np.abs(u))), 25)
    ax.contour(xx / a, yy / a, np.abs(u) / params["amplitude_m"], levels=lvl, linewidths=0.6)
    for cx in (-d / 2 / a, d / 2 / a):
        ax.add_patch(plt.Circle((cx, 0.0), 1.0, color="white", fill=True, ec="k", lw=1.2))
    ax.set_aspect("equal")
    ax.set_xlabel("x / a")
    ax.set_ylabel("y / a")
    ax.set_title("Iso-contours of |u|")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    results_path = HERE / "results.json"
    verdict_path = HERE / "verdict.json"
    if len(sys.argv) > 1:
        results_path = Path(sys.argv[1])
        verdict_path = Path(sys.argv[2]) if len(sys.argv) > 2 else results_path.parent / "verdict.json"
    out_dir = HERE / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, verdict = load(results_path, verdict_path)
    fig_convergence(results, out_dir / "fig_convergence.png")
    fig_forces(results, verdict, out_dir / "fig_forces.png")
    fig_field(results, out_dir / "fig_field.png")
    print("wrote", sorted(p.name for p in out_dir.glob("fig_*.png")))


if __name__ == "__main__":
    main()
