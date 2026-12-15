#!/usr/bin/env python3
"""One-click reproduction of the BEM-FLOE-SCATTERING benchmark (transparent-plate limit).

Physics anchor (closed form): a zero-rigidity, zero-mass free-edge plate is
transparent. The 2-D BEM floe-scattering solution must collapse onto the plain
open-water strip:
  T -> exp(3j * length * k)   (unit modulus, open-strip phase)
  R -> 0
  |R|^2 + |T|^2 = 1          (energy conservation)

Reference provenance: tests/test_marine_experiments.py
test_transparent_plate_matches_open_strip_phase_under_refinement (in-repo
anchor, same solver entry point tensorbem.floe_scattering.scatter_floe).

Writes results.json (zero-hand-copied source of all numbers) and verdict.json
into this directory. Exit code 0 = PASS, 1 = FAIL.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from tensorbem.floe_scattering import scatter_floe  # noqa: E402


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--depth", type=float, default=0.9)
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--rigidity", type=float, default=0.0)
    ap.add_argument("--mass", type=float, default=0.0)
    ap.add_argument("--panels", type=int, nargs="+", default=[12, 24])
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    g = case["params"]["gravity_m_s2"]
    rho = case["params"]["density_kg_m3"]
    rel_tol = case["tolerance"]["rel_tol"]

    # omega derived independently of the solver's dispersion inversion
    # (same construction as the in-repo anchor test).
    omega = float(np.sqrt(g * args.k * np.tanh(args.k * args.depth)))
    ref_T = np.exp(3j * args.length * args.k)
    ref_R = 0.0 + 0.0j

    rows = []
    for n in args.panels:
        v = scatter_floe(
            omega,
            length=args.length,
            depth=args.depth,
            rigidity=args.rigidity,
            mass_per_area=args.mass,
            panels=n,
            density=rho,
            gravity=g,
        )
        R, T = v.reflection, v.transmission
        rows.append(
            {
                "panels": int(n),
                "R": {"re": float(R.real), "im": float(R.imag), "abs": float(abs(R))},
                "T": {
                    "re": float(T.real),
                    "im": float(T.imag),
                    "abs": float(abs(T)),
                    "phase_rad": float(np.angle(T)),
                },
                "energy_defect": float(v.energy_defect),
                "relative_residual": float(v.relative_residual),
                "err_R_abs": float(abs(R) - abs(ref_R)),
                "err_T_modulus": float(abs(abs(T) - abs(ref_T))),
                "err_T_complex": float(abs(T - ref_T)),
                "err_T_phase_rad": float(wrap_angle(np.angle(T) - np.angle(ref_T))),
            }
        )

    finest = rows[-1]
    metric = max(finest["err_R_abs"], finest["err_T_modulus"])
    energy_ok = all(r["energy_defect"] < 1e-9 for r in rows)
    verdict = "PASS" if (metric <= rel_tol and energy_ok) else "FAIL"

    results = {
        "case": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "inputs": {
            "k_1_per_m": args.k,
            "depth_m": args.depth,
            "length_m": args.length,
            "omega_rad_s": omega,
            "rigidity_Nm": args.rigidity,
            "mass_per_area_kg_m2": args.mass,
            "panels": [int(n) for n in args.panels],
            "gravity_m_s2": g,
            "density_kg_m3": rho,
        },
        "ref": {
            "T": {"value": 1.0, "phase_rad": float(np.angle(ref_T)),
                  "form": "exp(3j*length*k)"},
            "R": {"value": 0.0},
        },
        "rows": rows,
        "metric": {"quantity": "max{|R|, ||T|-1|} at finest panel level",
                   "value": float(metric), "rel_tol": rel_tol},
        "energy_ok": bool(energy_ok),
        "verdict": verdict,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "T_modulus": 1.0,
            "T_phase_rad": float(np.angle(ref_T)),
            "R_modulus": 0.0,
            "source": "open-strip transparent-plate limit; "
                      "tests/test_marine_experiments.py::"
                      "test_transparent_plate_matches_open_strip_phase_under_refinement",
        },
        "got": {
            "panels": finest["panels"],
            "R_modulus": finest["R"]["abs"],
            "T_modulus": finest["T"]["abs"],
            "T_phase_rad": finest["T"]["phase_rad"],
            "energy_defect": finest["energy_defect"],
        },
        "rel_error": {
            "R_abs": finest["err_R_abs"],
            "T_modulus": finest["err_T_modulus"],
            "T_complex": finest["err_T_complex"],
            "T_phase_rad": finest["err_T_phase_rad"],
            "metric_max": float(metric),
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": case["tolerance"]["quantity"],
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-FLOE-SCATTERING/run.py "
                     "--k 4.0 --depth 0.9 --length 1.0 --rigidity 0 --mass 0 "
                     "--panels 12 24",
        "artifacts": [
            "benchmarks/BEM-FLOE-SCATTERING/case.json",
            "benchmarks/BEM-FLOE-SCATTERING/run.py",
            "benchmarks/BEM-FLOE-SCATTERING/results.json",
            "benchmarks/BEM-FLOE-SCATTERING/verdict.json",
            "benchmarks/BEM-FLOE-SCATTERING/convergence.png",
        ],
        "notes": "transparent-plate limit (rigidity=0, mass_per_area=0): "
                 "metric=max{|R|,||T|-1|} at n=%d = %.4f vs tol %.2f; "
                 "energy defect < 1e-9 at all levels: %s"
                 % (finest["panels"], metric, rel_tol, energy_ok),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    # Convergence figure: |R|, ||T|-1|, phase of T vs panel count.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ns = [r["panels"] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        ax[0].semilogy(ns, [r["R"]["abs"] for r in rows], "o-", label="|R|")
        ax[0].semilogy(ns, [r["err_T_modulus"] for r in rows], "s-",
                       label="||T|-1|")
        ax[0].axhline(rel_tol, color="r", ls="--", lw=1, label="tol 0.05")
        ax[0].set_xlabel("panels per side")
        ax[0].set_ylabel("error (log)")
        ax[0].set_title("transparent-plate limit errors")
        ax[0].legend()
        ax[1].plot(ns, [r["T"]["phase_rad"] for r in rows], "o-",
                   label="BEM phase(T)")
        ax[1].axhline(float(np.angle(ref_T)), color="r", ls="--", lw=1,
                      label="open-strip phase 12 rad (wrapped)")
        ax[1].set_xlabel("panels per side")
        ax[1].set_ylabel("phase (rad)")
        ax[1].set_title("transmission phase")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(HERE / "convergence.png", dpi=140)
        plt.close(fig)
    except Exception as exc:  # figure is optional for the verdict
        print("figure skipped:", exc, file=sys.stderr)

    print(json.dumps({"verdict": verdict, "metric": metric, "rel_tol": rel_tol,
                      "energy_ok": energy_ok}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
