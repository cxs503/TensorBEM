#!/usr/bin/env python3
"""Merge per-case results into the final results.json + verdict.json + figures.

Assembles the TENSORBEM-HELMHOLTZ-SPHERE-MIE study from the per-case JSON
files written by run_case.py (parallel cluster shards).  The Mie reference
values are recomputed here (independent partial-wave sum) and cross-checked
against every per-case row, so the final table is zero-hand-copy.

Usage:
    PYTHONPATH=src python3 merge.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.special import spherical_jn, spherical_yn

CASE = json.loads((HERE / "case.json").read_text())
RADIUS = float(CASE["params"]["radius_m"])
SIGMA_TOL = float(CASE["tolerance"]["sigma_rel_tol"])
BACK_TOL = float(CASE["tolerance"]["backscatter_rel_tol"])


def mie_coefficients(ka: float, n_terms: int) -> np.ndarray:
    out = np.empty(n_terms + 1, dtype=np.complex128)
    for n in range(n_terms + 1):
        dj = float(spherical_jn(n, ka, derivative=True))
        dy = float(spherical_yn(n, ka, derivative=True))
        out[n] = -dj / (dj + 1j * dy)
    return out


def mie_sigma_over_pi_a2(ka: float, n_terms: int = 50) -> float:
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    return float(4.0 / ka**2 * np.sum((2.0 * orders + 1.0) * np.abs(A) ** 2))


def mie_backscatter_intensity(ka: float, n_terms: int = 50) -> float:
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    f = (1.0 / ka) * np.sum((2.0 * orders + 1.0) * A * (-1.0) ** orders)
    return float(np.abs(f) ** 2)


def load_rows() -> dict:
    """Load per-case rows, keyed by (ka, sub)."""
    rows = {}
    for p in sorted(HERE.glob("case_result_*.json")):
        row = json.loads(p.read_text())
        ka, sub = row["ka"], row["subdivisions"]
        # cross-check the row's Mie reference against an independent recompute
        ref_sigma = mie_sigma_over_pi_a2(ka)
        ref_back = mie_backscatter_intensity(ka)
        if abs(row["ref_sigma_over_pi_a2"] - ref_sigma) / ref_sigma > 1e-5:
            raise RuntimeError(f"row {p.name} sigma ref mismatch: {row['ref_sigma_over_pi_a2']} vs {ref_sigma}")
        if abs(row["ref_backscatter_intensity"] - ref_back) / ref_back > 1e-5:
            raise RuntimeError(f"row {p.name} back ref mismatch: {row['ref_backscatter_intensity']} vs {ref_back}")
        rows[(ka, sub)] = row
    return rows


def make_figures(rows: list, conv_rows: list, dirs: list) -> list:
    figs = []
    ka_grid = np.linspace(0.2, 8.2, 201)
    mie_curve = np.array([mie_sigma_over_pi_a2(float(x)) for x in ka_grid])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(ka_grid, mie_curve, "k-", lw=1.5, label="Mie series (exact)")
    for i, r in enumerate(rows):
        ax.plot(r["ka"], r["sigma_over_pi_a2"], "o", ms=9,
                color="tab:blue" if r["sigma_pass"] else "tab:red",
                label=f"BEM ({r['panel_count']} panels)" if i == 0 else None)
    ax.fill_between(ka_grid, mie_curve * (1 - SIGMA_TOL), mie_curve * (1 + SIGMA_TOL),
                    color="green", alpha=0.15, label=f"±{SIGMA_TOL*100:.0f}% tolerance")
    ax.set_xlabel("ka")
    ax.set_ylabel(r"scattering cross-section $\sigma/(\pi a^2)$")
    ax.set_title("Rigid sphere scattering: BEM vs Mie series")
    ax.legend()
    ax.grid(alpha=0.3)
    p = HERE / "fig_sigma_vs_ka.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p.name))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    back_curve = np.array([mie_backscatter_intensity(float(x)) for x in ka_grid])
    ax.plot(ka_grid, back_curve, "k-", lw=1.5, label="Mie series (exact)")
    for i, r in enumerate(rows):
        ax.plot(r["ka"], r["backscatter_intensity"], "o", ms=9,
                color="tab:blue" if r["backscatter_pass"] else "tab:red",
                label=f"BEM ({r['panel_count']} panels)" if i == 0 else None)
    ax.fill_between(ka_grid, back_curve * (1 - BACK_TOL), back_curve * (1 + BACK_TOL),
                    color="green", alpha=0.15, label=f"±{BACK_TOL*100:.0f}% tolerance")
    ax.set_xlabel("ka")
    ax.set_ylabel(r"backscattering intensity $|f(\pi)|^2$")
    ax.set_title("Rigid sphere backscattering: BEM vs Mie series")
    ax.legend()
    ax.grid(alpha=0.3)
    p = HERE / "fig_backscatter_vs_ka.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p.name))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for ka in sorted({r["ka"] for r in conv_rows}):
        sub = sorted([r for r in conv_rows if r["ka"] == ka], key=lambda r: r["panel_count"])
        ax.semilogy([r["panel_count"] for r in sub],
                    [max(r["sigma_rel_error"], 1e-6) for r in sub], "o-", label=f"ka={ka}")
    ax.axhline(SIGMA_TOL, color="red", ls="--", label=f"tolerance {SIGMA_TOL*100:.0f}%")
    ax.set_xlabel("panel count")
    ax.set_ylabel("relative error of sigma/(pi a^2)")
    ax.set_title("Mesh convergence (sigma)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    p = HERE / "fig_convergence.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p.name))

    if dirs:
        fig, axes = plt.subplots(1, len(dirs), figsize=(6.5 * len(dirs), 5))
        for ax, d in zip(np.atleast_1d(axes), dirs):
            ax.plot(d["theta_deg"], d["ff_mie"], "k-", lw=1.5, label="Mie (exact)")
            ax.plot(d["theta_deg"], d["ff_bem"], "b--", lw=1.5,
                    label=f"BEM ({d['panel_count']} panels)")
            ax.set_xlabel(r"$\theta$ from incident direction [deg]")
            ax.set_ylabel(r"$|f(\theta)|$")
            ax.set_title(f"ka={d['ka']}")
            ax.legend()
            ax.grid(alpha=0.3)
        p = HERE / "fig_directivity.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        figs.append(str(p.name))
    return figs


def main() -> int:
    all_rows = load_rows()
    main_specs = [(s["ka"], s["subdivisions"]) for s in CASE["study"]["main"]]
    conv_specs = [(s["ka"], s["subdivisions"]) for s in CASE["study"]["convergence"]]
    missing_main = [s for s in main_specs if s not in all_rows]
    if missing_main:
        raise RuntimeError(f"missing main per-case rows: {missing_main}")

    rows = [all_rows[s] for s in main_specs]
    # convergence rows are optional (finer-mesh shards may still be in flight)
    conv_rows = [all_rows[s] for s in conv_specs if s in all_rows]
    # directivity: prefer per-case directivity_*.json files (re-solved), else
    # the row-embedded directivity (run_case.py --directivity)
    dirs = []
    for p in sorted(HERE.glob("directivity_*.json")):
        d = json.loads(p.read_text())
        dirs.append(d)
    if not dirs:
        dirs = [r["directivity"] for r in rows if "directivity" in r]

    data = {
        "case": CASE["code"],
        "mission_id": 30737,
        "round": 1,
        "solver": "tensorbem.acoustic3d (exterior Helmholtz BEM, CHIEF n=5)",
        "params": CASE["params"],
        "reference": "Mie series, independently recomputed (see case.json ref entries)",
        "rows": rows,
        "convergence_rows": conv_rows,
        "directivity": dirs,
        "figures": make_figures(rows, conv_rows, dirs),
        "tolerance": {"sigma_rel_tol": SIGMA_TOL, "backscatter_rel_tol": BACK_TOL},
    }
    data["sha256"] = {"results_json": "", "run_script": ""}
    blob = json.dumps(data, indent=2, default=str) + "\n"
    data["sha256"]["results_json"] = hashlib.sha256(blob.encode()).hexdigest()
    data["sha256"]["run_script"] = hashlib.sha256((HERE / "run.py").read_bytes()).hexdigest()
    (HERE / "results.json").write_text(json.dumps(data, indent=2, default=str) + "\n")

    worst_sigma = max(r["sigma_rel_error"] for r in rows)
    worst_back = max(r["backscatter_rel_error"] for r in rows)
    verdict = {
        "mission_id": 30737,
        "round": 1,
        "verdict": "PASS" if all(r["sigma_pass"] and r["backscatter_pass"] for r in rows) else "FAIL",
        "ref": {
            "sigma": {f"ka={r['ka']}": r["ref_sigma_over_pi_a2"] for r in rows},
            "backscatter": {f"ka={r['ka']}": r["ref_backscatter_intensity"] for r in rows},
        },
        "got": {
            "sigma": {f"ka={r['ka']}": r["sigma_over_pi_a2"] for r in rows},
            "backscatter": {f"ka={r['ka']}": r["backscatter_intensity"] for r in rows},
        },
        "rel_error": {
            "sigma": {f"ka={r['ka']}": r["sigma_rel_error"] for r in rows},
            "backscatter": {f"ka={r['ka']}": r["backscatter_rel_error"] for r in rows},
        },
        "tolerance": {
            "sigma_rel_tol": SIGMA_TOL,
            "backscatter_rel_tol": BACK_TOL,
            "quantity": "sigma/(pi*a^2) vs Mie series (worst of 5 ka) <5%; backscattering |f(pi)|^2 (worst of 5 ka) <10%",
        },
        "worst_sigma_rel_error": worst_sigma,
        "worst_backscatter_rel_error": worst_back,
        "repro_cmd": "PYTHONPATH=src python3 papers/artifacts/tensorbem-helmholtz-sphere-mie/run.py",
        "artifacts": [
            "papers/artifacts/tensorbem-helmholtz-sphere-mie/results.json",
            "papers/artifacts/tensorbem-helmholtz-sphere-mie/fig_sigma_vs_ka.png",
            "papers/artifacts/tensorbem-helmholtz-sphere-mie/fig_backscatter_vs_ka.png",
            "papers/artifacts/tensorbem-helmholtz-sphere-mie/fig_convergence.png",
            "papers/artifacts/tensorbem-helmholtz-sphere-mie/fig_directivity.png",
        ],
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str) + "\n")
    print(f"merged {len(rows)} main + {len(conv_rows)} conv rows")
    print(f"worst sigma rel error: {worst_sigma*100:.3f}% (tol {SIGMA_TOL*100:.0f}%)")
    print(f"worst backscatter rel error: {worst_back*100:.3f}% (tol {BACK_TOL*100:.0f}%)")
    print(f"VERDICT: {'PASS' if all(r['sigma_pass'] and r['backscatter_pass'] for r in rows) else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
