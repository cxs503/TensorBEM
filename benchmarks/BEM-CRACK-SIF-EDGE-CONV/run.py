#!/usr/bin/env python3
"""Run the BEM-CRACK-SIF-EDGE-CONV benchmark (R3 verification, mission m31718).

Constant-DD BEM convergence study for the single-edge-crack Mode-I SIF
(a/W -> 0) against the Tada closed form K_I = 1.12*sigma*sqrt(pi*a).

One-click reproduction:
    PYTHONPATH=src python3 benchmarks/BEM-CRACK-SIF-EDGE-CONV/run.py \
        --mission m31718 --round 3

Writes results.json (+ convergence.png / cod_profile.png) into --out.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

# Ensure the package is importable
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tensorbem.crack_sif import (
    analytical_edge_sif,
    edge_convergence_study,
)

# ---------------------------------------------------------------------------
# Benchmark parameters (from case.json spec)
# ---------------------------------------------------------------------------
SIGMA = 100.0e6       # 100 MPa remote tension
A = 0.01              # 10 mm crack length
YOUNG = 2.0e11        # 200 GPa (steel)
POISSON = 0.3
N_LIST = [10, 40, 160, 640]
N_FIT = 3             # fixed tip-extraction window (R2 fix; see test_crack_sif_conv_rate.py)
METHOD = "constant"
REL_TOL = 0.05        # 5% tolerance


def richardson_rates(sifs: list[float], n_list: list[int]) -> dict:
    """Richardson convergence rates from successive SIF differences.

    For K(h) = K0 + c*h^p with mesh ratio r = n_{k+1}/n_k = 4,
    p_k = log(|K_k - K_{k+1}| / |K_{k+1} - K_{k+2}|) / log(r).
    """
    rates = []
    for k in range(len(sifs) - 2):
        d1 = abs(sifs[k] - sifs[k + 1])
        d2 = abs(sifs[k + 1] - sifs[k + 2])
        r = n_list[k + 1] / n_list[k]
        rates.append(math.log(d1 / d2) / math.log(r))
    return {"p1": rates[0], "p2": rates[1], "mean": 0.5 * (rates[0] + rates[1])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEM-CRACK-SIF-EDGE-CONV benchmark")
    parser.add_argument("--out", type=str,
                        default=str(pathlib.Path(__file__).resolve().parent),
                        help="Output directory")
    parser.add_argument("--mission", type=str, default="m31718", help="Mission id")
    parser.add_argument("--round", type=int, default=3, help="Verification round")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("BEM-CRACK-SIF-EDGE-CONV benchmark")
    print(f"  mission = {args.mission} (round {args.round})")
    print(f"  sigma = {SIGMA/1e6:.1f} MPa")
    print(f"  a     = {A*1e3:.1f} mm")
    print(f"  E     = {YOUNG/1e9:.1f} GPa")
    print(f"  nu    = {POISSON}")
    print(f"  method= {METHOD}")
    print(f"  n_fit = {N_FIT}")
    print(f"  K_ref = {analytical_edge_sif(SIGMA, A):.6f} Pa*sqrt(m)")
    print(f"  tol   = {REL_TOL*100:.1f}%")
    print()

    # Run convergence study (fixed n_fit=3 at every level — R2 fix)
    results = edge_convergence_study(
        SIGMA, A, YOUNG, POISSON, N_LIST, METHOD, N_FIT
    )

    got_values = [r.sif_got for r in results]
    errors = [r.error_pct for r in results]
    for r in results:
        print(f"  n={r.n_elements:4d}: K={r.sif_got:.6f} Pa*sqrt(m), err={r.error_pct:.4f}%")

    all_pass = all(e < REL_TOL * 100 for e in errors)
    verdict = "PASS" if all_pass else "FAIL"
    rates = richardson_rates(got_values, N_LIST)
    print(f"\n  Richardson rates: p1={rates['p1']:.4f}, p2={rates['p2']:.4f}, "
          f"mean={rates['mean']:.4f} (theory: 2.0)")
    print(f"  Verdict: {verdict}")

    # Write results.json
    results_data = {
        "mission_id": args.mission,
        "round": args.round,
        "benchmark_code": "BEM-CRACK-SIF-EDGE-CONV",
        "params": {
            "sigma_Pa": SIGMA,
            "a_m": A,
            "E_Pa": YOUNG,
            "poisson": POISSON,
            "method": METHOD,
            "n_fit": N_FIT,
            "mesh_levels": N_LIST,
        },
        "ref": {
            "K_I_exact": analytical_edge_sif(SIGMA, A),
            "unit": "Pa*m^0.5",
            "source": "Tada, Paris & Irwin (2000), single-edge F(a/W) with F(0)=1.12",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
        },
        "results": [
            {
                "n_elements": r.n_elements,
                "K_I_got": r.sif_got,
                "error_pct": r.error_pct,
                "pass": r.error_pct < REL_TOL * 100,
            }
            for r in results
        ],
        "richardson": rates,
        "verdict": verdict,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"\n  Results written to {out_dir / 'results.json'}")

    # Figures (report-grade)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_arr = np.array(N_LIST, dtype=float)
        k_arr = np.array(got_values) / 1e6  # MPa*sqrt(m)
        k_ref = analytical_edge_sif(SIGMA, A) / 1e6

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.loglog(n_arr, k_arr, "o-", color="tab:blue", label="constant-DD BEM")
        ax.axhline(k_ref, color="tab:red", ls="--", label="Tada closed form")
        ax.axhspan(k_ref * (1 - REL_TOL), k_ref * (1 + REL_TOL),
                   color="tab:green", alpha=0.15, label="±5% gate")
        # Richardson slope guide: K_n - K_{n+1} ~ h^p
        d = np.diff(k_arr)
        ax.loglog(n_arr[:-1], np.abs(d), "s--", color="tab:orange",
                  label=f"|ΔK| (slope p≈{rates['mean']:.2f})")
        ax.set_xlabel("elements n (mesh ratio 4)")
        ax.set_ylabel("K_I [MPa·m$^{1/2}$]")
        ax.set_title("Edge-crack Mode-I SIF convergence (n_fit=3)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "convergence.png", dpi=150)
        plt.close(fig)

        finest = results[-1]
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        ax2.plot(finest.cod_profile_x * 1e3, finest.cod_profile_got * 1e6,
                 "o-", ms=3, lw=1, color="tab:blue", label="DD BEM (n=640)")
        ax2.plot(finest.cod_profile_x * 1e3, finest.cod_profile_ref * 1e6,
                 "-", color="tab:red", lw=1.5,
                 label="centre-crack profile (shape ref)")
        ax2.set_xlabel("x [mm]")
        ax2.set_ylabel("D_y [µm]")
        ax2.set_title("Crack-face displacement discontinuity, n=640")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(out_dir / "cod_profile.png", dpi=150)
        plt.close(fig2)
        print(f"  Figures written to {out_dir}")
    except Exception as exc:  # figures are not part of the PASS/FAIL gate
        print(f"  [warn] figure generation skipped: {exc}")


if __name__ == "__main__":
    main()
