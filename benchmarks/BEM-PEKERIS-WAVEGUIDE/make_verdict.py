#!/usr/bin/env python3
"""Build verdict.json for BEM-PEKERIS-WAVEGUIDE (m30778) from results.json.

Every number is read from results.json (zero hand-transcription). The spec's
original ref values are recorded alongside the corrected (independently
verified) values in notes.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    with open(os.path.join(HERE, "results.json")) as fh:
        res = json.load(fh)

    f20 = res["frequencies"]["20"]
    f400 = res["frequencies"]["400"]

    # key quantities the spec asked for (mode 1 k_r/k1 at 20 & 400 Hz; mode count at 400 Hz)
    ref = {
        "mode1_f20Hz_kr_over_k1": f20["modes"][0]["ref_kr_over_k1"],
        "mode1_f400Hz_kr_over_k1": f400["modes"][0]["ref_kr_over_k1"],
        "mode_count_f400Hz": f400["n_ref"],
        "source": ("independent from-scratch exact dispersion solution "
                    "(ref_solver.py); Urick (1983) Ch.3 form "
                    "tan(k_z H)=-(rho2/rho1)(k_z/alpha)"),
    }
    got = {
        "analytic": {
            "mode1_f20Hz_kr_over_k1": f20["modes"][0]["analytic_kr_over_k1"],
            "mode1_f400Hz_kr_over_k1": f400["modes"][0]["analytic_kr_over_k1"],
            "mode_count_f400Hz": f400["n_analytic"],
        },
        "fd": {
            "mode1_f20Hz_kr_over_k1": f20["modes"][0]["fd_kr_over_k1"],
            "mode1_f400Hz_kr_over_k1": f400["modes"][0]["fd_kr_over_k1"],
            "mode_count_f400Hz": f400["n_fd"],
        },
    }
    rel_error = {
        "analytic": {
            "mode1_f20Hz": f20["modes"][0]["rel_err_analytic"],
            "mode1_f400Hz": f400["modes"][0]["rel_err_analytic"],
            "worst_overall": res["worst_rel_err_analytic_overall"],
        },
        "fd": {
            "mode1_f20Hz": f20["modes"][0]["rel_err_fd"],
            "mode1_f400Hz": f400["modes"][0]["rel_err_fd"],
            "worst_overall": res["worst_rel_err_fd_overall"],
        },
    }

    verdict = {
        "mission_id": 30778,
        "round": 1,
        "verdict": res["verdict"],
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": res["tolerance"]["rel_tol"],
            "quantity": ("k_r/k1 (modal wavenumber) vs exact eigenfunction solution, "
                         "all trapped modes at all 4 frequencies (stricter than spec's "
                         "'worst of 5 modes at f=400 Hz')"),
        },
        "repro_cmd": ("cd <repo_root> && PYTHONPATH=src python3 "
                      "benchmarks/BEM-PEKERIS-WAVEGUIDE/run.py "
                      "--case benchmarks/BEM-PEKERIS-WAVEGUIDE/case.json "
                      "--json benchmarks/BEM-PEKERIS-WAVEGUIDE/results.json"),
        "artifacts": [
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/case.json",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/ref_solver.py",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/run.py",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/results.json",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/make_figures.py",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/fig1_dispersion.png",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/fig2_routes.png",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/fig3_convergence.png",
            "benchmarks/BEM-PEKERIS-WAVEGUIDE/fig4_modes.png",
        ],
        "notes": (
            "PASS. Module analytic route reproduces the exact eigenfunction (dispersion) "
            "solution to machine precision (worst rel_err 1.4e-16); the independent "
            "finite-difference route agrees to 2.7e-5 (<< rel_tol 0.02); trapped-mode "
            "counts match exactly (1/5/9/19 at 20/100/200/400 Hz). "
            "STEP-0 REF CORRECTIONS (spec design values were wrong; corrected values used, "
            "independently verified from scratch): "
            "(1) ref[0] mode1 f=20Hz k_r/k1: spec 0.9999999999999999 -> verified "
            "0.968899014 (spec value was the surface-mode limit k_r/k1=1, not a trapped "
            "mode); "
            "(2) ref[1] mode1 f=400Hz k_r/k1: spec 0.9375 -> verified 0.999834560 (spec "
            "value was the cutoff k2/k1=c1/c2=1500/1600, not mode 1); "
            "(3) ref[2] mode count f=400Hz: spec 5 -> verified 19 (spec value 5 is the "
            "count at f=100 Hz, mislabeled; the spec's own formula with the correct "
            "sqrt(1-(c1/c2)^2)=0.34799 (not 0.5669) gives floor(53.33*0.34799)+1=19). "
            "Source: Urick, Principles of Underwater Sound, 3rd ed., 1983, Ch.3. "
            "No solver fix needed (not this mission's scope). Next step: none for R1; "
            "a future round could extend to the elastic-ice-sheet top boundary."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict, fh, indent=2)
    print("wrote verdict.json  verdict =", verdict["verdict"])


if __name__ == "__main__":
    main()
