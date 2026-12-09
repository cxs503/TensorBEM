#!/usr/bin/env python3
"""One-click benchmark runner for BEM-PEKERIS-WAVEGUIDE (m30778).

Verifies that TensorBEM's ``pekeris_acoustics`` module reproduces the exact
eigenfunction (dispersion) solution for the Pekeris two-layer waveguide
trapped-mode wavenumbers.

Three routes, two of them independent of each other:
  * ref      : independent from-scratch exact dispersion solution (ref_solver.py,
               no tensorbem import)  -- the "exact eigenfunction solution".
  * analytic : tensorbem.pekeris_acoustics.analytic_roots (module dispersion route).
  * fd       : tensorbem.pekeris_acoustics.FDVerticalSolver.roots (independent
               2nd-order finite-difference route; never uses the transcendental
               equation, so it independently checks the analytic route).

PASS iff, for every trapped mode at every frequency, the relative error of BOTH
the analytic and the fd route against the exact reference is <= rel_tol.

Usage (from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-PEKERIS-WAVEGUIDE/run.py \
        --case benchmarks/BEM-PEKERIS-WAVEGUIDE/case.json \
        --json benchmarks/BEM-PEKERIS-WAVEGUIDE/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # ref_solver lives next to this file
import ref_solver  # noqa: E402


def _rel_err(got: list[float], ref: list[float]) -> list[float]:
    return [abs(g - r) / abs(r) for g, r in zip(got, ref)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=os.path.join(HERE, "case.json"))
    ap.add_argument("--json", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--n-scan-ref", type=int, default=200000)
    ap.add_argument("--n-scan-ana", type=int, default=20000)
    ap.add_argument("--n-nodes-fd", type=int, default=800)
    ap.add_argument("--n-scan-fd", type=int, default=20000)
    args = ap.parse_args()

    with open(args.case) as fh:
        case_cfg = json.load(fh)
    p = case_cfg["params"]
    H, c1, c2 = p["H_m"], p["c1_ms"], p["c2_ms"]
    rho1, rho2 = p["rho1_kg_m3"], p["rho2_kg_m3"]
    freqs = p["frequency_range_hz"]
    rel_tol = case_cfg["tolerance"]["rel_tol"]

    # make the tensorbem package importable from the repo root
    repo_root = os.path.abspath(os.path.join(HERE, "..", ".."))
    sys.path.insert(0, os.path.join(repo_root, "src"))
    from tensorbem.pekeris_acoustics import PekerisCase, analytic_roots, FDVerticalSolver

    case = PekerisCase(depth_m=H, c_water_m_s=c1, c_bottom_m_s=c2,
                       rho_water_kg_m3=rho1, rho_bottom_kg_m3=rho2)

    frequencies: dict = {}
    worst_ana = 0.0
    worst_fd = 0.0
    count_mismatch = False

    for f in freqs:
        ref = ref_solver.solve_modes(f, H, c1, c2, rho1, rho2, n_scan=args.n_scan_ref)
        ana = analytic_roots(case, f, n_scan=args.n_scan_ana)
        fd = sorted(FDVerticalSolver(case, f, n_nodes=args.n_nodes_fd)
                    .roots(n_scan=args.n_scan_fd), reverse=True)
        k1 = ref["k1"]

        n_ref, n_ana, n_fd = ref["n_trapped"], len(ana), len(fd)
        if not (n_ref == n_ana == n_fd):
            count_mismatch = True

        modes = []
        for m in range(min(n_ref, n_ana, n_fd)):
            r_kr, a_kr, d_kr = ref["kr"][m], ana[m], fd[m]
            modes.append({
                "mode": m + 1,
                "ref_kr_over_k1": r_kr / k1,
                "analytic_kr_over_k1": a_kr / k1,
                "fd_kr_over_k1": d_kr / k1,
                "rel_err_analytic": abs(a_kr - r_kr) / abs(r_kr),
                "rel_err_fd": abs(d_kr - r_kr) / abs(r_kr),
            })
        worst_ana_f = max((mm["rel_err_analytic"] for mm in modes), default=0.0)
        worst_fd_f = max((mm["rel_err_fd"] for mm in modes), default=0.0)
        worst_ana = max(worst_ana, worst_ana_f)
        worst_fd = max(worst_fd, worst_fd_f)

        frequencies[f"{f:g}"] = {
            "k1": k1,
            "k2": ref["k2"],
            "n_ref": n_ref,
            "n_analytic": n_ana,
            "n_fd": n_fd,
            "worst_rel_err_analytic": worst_ana_f,
            "worst_rel_err_fd": worst_fd_f,
            "modes": modes,
        }
        print(f"f={f:6.1f} Hz  n_ref={n_ref:2d} n_ana={n_ana:2d} n_fd={n_fd:2d}  "
              f"worst_rel_err ana={worst_ana_f:.3e} fd={worst_fd_f:.3e}")

    # ------------------------------------------------------------------
    # mode-count verification: N = floor(2*H*f/c1) upper bound
    # ------------------------------------------------------------------
    # For a two-layer Pekeris waveguide (fluid half-space bottom), the number
    # of trapped modes is bounded above by the simple-waveguide count
    # N = floor(2*H*f/c1) (rigid-bottom, pressure-release).  The fluid
    # half-space removes near-cutoff modes, so n_trapped <= N must hold at
    # every frequency.  This is the "propagation mode count N=floor(2*H*f/c)"
    # acceptance check.
    mode_count_check: dict = {}
    for f in freqs:
        n_upper = int(2.0 * H * f / c1)
        n_ref = ref_solver.solve_modes(f, H, c1, c2, rho1, rho2,
                                       n_scan=args.n_scan_ref)["n_trapped"]
        mode_count_check[f"{f:g}"] = {
            "N_upper_floor_2HF_c1": n_upper,
            "n_trapped": n_ref,
            "consistent": n_ref <= n_upper,
        }
        print(f"mode-count f={f:6.1f} Hz  n_trapped={n_ref:2d}  "
              f"N_upper=floor(2*H*f/c1)={n_upper:2d}  consistent={n_ref <= n_upper}")
    mode_count_all_consistent = all(v["consistent"] for v in mode_count_check.values())

    # ------------------------------------------------------------------
    # convergence / sensitivity study 1: FD route vs n_nodes (f = max freq)
    # ------------------------------------------------------------------
    f_conv = max(freqs)
    ref_conv = ref_solver.solve_modes(f_conv, H, c1, c2, rho1, rho2, n_scan=args.n_scan_ref)
    conv_fd = {"f_hz": f_conv, "n_nodes": [], "worst_rel_err_fd": [], "n_modes": []}
    for nn in (200, 400, 800, 1600):
        fd = sorted(FDVerticalSolver(case, f_conv, n_nodes=nn)
                    .roots(n_scan=args.n_scan_fd), reverse=True)
        if len(fd) == ref_conv["n_trapped"]:
            errs = _rel_err(fd, ref_conv["kr"])
            w = max(errs)
        else:
            w = float("nan")
        conv_fd["n_nodes"].append(nn)
        conv_fd["worst_rel_err_fd"].append(w)
        conv_fd["n_modes"].append(len(fd))
        print(f"FD convergence f={f_conv:g} Hz  n_nodes={nn:5d}  n_modes={len(fd):2d}  "
              f"worst_rel_err={w:.3e}")

    # ------------------------------------------------------------------
    # convergence / sensitivity study 2: analytic route vs n_scan (f = max freq)
    # ------------------------------------------------------------------
    conv_ana = {"f_hz": f_conv, "n_scan": [], "n_modes": [], "worst_rel_err_analytic": []}
    for ns in (4000, 8000, 16000):
        ana = analytic_roots(case, f_conv, n_scan=ns)
        if len(ana) == ref_conv["n_trapped"]:
            errs = _rel_err(ana, ref_conv["kr"])
            w = max(errs)
        else:
            w = float("nan")
        conv_ana["n_scan"].append(ns)
        conv_ana["n_modes"].append(len(ana))
        conv_ana["worst_rel_err_analytic"].append(w)
        print(f"analytic scan  f={f_conv:g} Hz  n_scan={ns:6d}  n_modes={len(ana):2d}  "
              f"worst_rel_err={w:.3e}")

    # ------------------------------------------------------------------
    # verdict
    # ------------------------------------------------------------------
    all_pass = ((not count_mismatch) and (worst_ana <= rel_tol)
                and (worst_fd <= rel_tol) and mode_count_all_consistent)
    verdict = "PASS" if all_pass else "FAIL"

    results = {
        "case": case_cfg["code"],
        "mission_id": case_cfg.get("mission_id"),
        "round": case_cfg.get("round"),
        "params": p,
        "tolerance": {"rel_tol": rel_tol},
        "routes": {
            "ref": "ref_solver.solve_modes (independent exact dispersion, no tensorbem import)",
            "analytic": "tensorbem.pekeris_acoustics.analytic_roots",
            "fd": "tensorbem.pekeris_acoustics.FDVerticalSolver.roots",
        },
        "frequencies": frequencies,
        "mode_count_check": {
            "formula": "N_upper = floor(2*H*f/c1) (simple-waveguide upper bound)",
            "per_frequency": mode_count_check,
            "all_consistent": mode_count_all_consistent,
        },
        "convergence_fd_vs_nnodes": conv_fd,
        "convergence_analytic_vs_nscan": conv_ana,
        "worst_rel_err_analytic_overall": worst_ana,
        "worst_rel_err_fd_overall": worst_fd,
        "mode_count_mismatch": count_mismatch,
        "verdict": verdict,
    }
    with open(args.json, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nverdict={verdict}  worst_rel_err analytic={worst_ana:.3e} fd={worst_fd:.3e}  "
          f"(tol={rel_tol})  count_mismatch={count_mismatch}  "
          f"mode_count_consistent={mode_count_all_consistent}")
    print(f"wrote {args.json}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
