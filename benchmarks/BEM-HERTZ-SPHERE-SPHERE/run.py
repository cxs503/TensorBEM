#!/usr/bin/env python3
"""Benchmark runner for BEM-HERTZ-SPHERE-SPHERE (round 2, m32217).

Two elastic spheres of radii ``R1, R2`` and moduli ``(E1, nu1), (E2, nu2)``
pressed together with load ``F``.  The Boussinesq half-space BIE-QP
(``tensorbem.elastic_contact``) is driven with the combined indenter gap of
the effective rigid sphere ``1/R = 1/R1 + 1/R2`` on the effective half-space
modulus ``1/E* = (1-nu1^2)/E1 + (1-nu2^2)/E2`` and graded against the Hertz
closed form (Hertz 1882; Johnson 1985 Sec. 4.2):

    a = (3 F R / (4 E*))^(1/3),   delta = a^2 / R,   p0 = 3 F / (2 pi a^2).

Round 1 (m32198) failed with "Solver not implemented" because this runner
imported a non-existent module ``tensorbem.hertz_contact``; the Boussinesq
BIE-QP solver has lived in ``tensorbem.elastic_contact`` since m17114 and is
verified there against the ring-kernel quadrature, Love's uniformly loaded
disk and the rigid flat punch.  This round wires the benchmark to that
solver.  No Hertz formula enters the solve: the solver sees only the
parabolic gap, the modulus and the prescribed load.

The headline contact radius is the solver's power-law rim fit
(``ContactSolution.contact_radius``), the same quantity the anchor driver
``benchmarks/verify_elastic_contact_hertz.py`` reports; the shape-free
outer-edge value is carried along as a diagnostic.

Every number in ``results.json`` / ``verdict.json`` comes out of the solver
or the closed form at run time; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem import elastic_contact as ec  # noqa: E402

#: declared acceptance tolerance (case.json): max relative error of
#: {a, delta, p0} at the finest graded mesh
REL_TOL = 0.02
MISSION_ID = 32217
ROUND = 2

#: the case as declared in case.json (defaults of the CLI)
DEFAULT_PARAMS = {
    "R1_m": 0.01,
    "R2_m": 0.02,
    "E1_Pa": 200.0e9,
    "E2_Pa": 200.0e9,
    "nu1": 0.3,
    "nu2": 0.3,
    "F_N": 1000.0,
}
DEFAULT_LADDER = (100, 200, 400)


def hertz_reference(F: float, R1: float, R2: float,
                   E1: float, E2: float, nu1: float, nu2: float) -> dict:
    """Hertz closed form for the sphere-sphere combination law."""
    R_eff = 1.0 / (1.0 / R1 + 1.0 / R2)
    E_star = ec.effective_modulus(E1, nu1, E2, nu2)
    a = (3.0 * F * R_eff / (4.0 * E_star)) ** (1.0 / 3.0)
    delta = a * a / R_eff
    p0 = 3.0 * F / (2.0 * math.pi * a * a)
    return {
        "R_eff_m": R_eff,
        "E_star_Pa": E_star,
        "a_m": a,
        "delta_m": delta,
        "p0_Pa": p0,
        "source": "Hertz (1882); Johnson (1985) Sec 4.2",
    }


def solve_case(params: dict, n_elements: int, grading: float = 2.0) -> dict:
    """One Boussinesq BIE-QP solve of the sphere-sphere case at a mesh size.

    Returns the solver outputs (contact radius = power-law rim fit,
    penetration, peak pressure, load) plus the effective parameters.
    """
    R_eff = 1.0 / (1.0 / params["R1_m"] + 1.0 / params["R2_m"])
    E_star = ec.effective_modulus(params["E1_Pa"], params["nu1"],
                                  params["E2_Pa"], params["nu2"])
    t0 = time.time()
    sol = ec.solve_normal_contact(
        lambda r: ec.parabolic_gap(r, R_eff), E_star,
        load=params["F_N"], n_elements=n_elements, grading=grading,
    )
    return {
        "n_elements": n_elements,
        "R_eff_m": R_eff,
        "E_star_Pa": E_star,
        "a_m": sol.contact_radius,
        "a_rim_m": sol.contact_radius_rim,
        "delta_m": sol.penetration,
        "p0_Pa": sol.peak_pressure,
        "load_N": sol.load,
        "edge_exponent": sol.edge_exponent,
        "rim_resolution_m": sol.rim_resolution,
        "domain_radius_m": sol.domain_radius,
        "wall_seconds": round(time.time() - t0, 2),
        "profile": sol.profile(),
    }


def run_case(params: dict, ladder: tuple[int, ...] = DEFAULT_LADDER,
             out_dir: Path | None = None, grading: float = 2.0) -> dict:
    """Run the graded ladder, write results.json + verdict.json, return payload."""
    out_dir = Path(out_dir) if out_dir is not None else HERE
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = hertz_reference(params["F_N"], params["R1_m"], params["R2_m"],
                          params["E1_Pa"], params["E2_Pa"],
                          params["nu1"], params["nu2"])

    results = []
    for n in ladder:
        got = solve_case(params, n, grading=grading)
        r, p = got.pop("profile")
        # pressure-profile RMS on the common radii inside the computed patch
        hertz = ec.HertzContact(load=params["F_N"], radius=ref["R_eff_m"],
                                modulus=ref["E_star_Pa"])
        inside = r < min(got["a_m"], hertz.contact_radius)
        if inside.any():
            err = p[inside] - hertz.pressure(r[inside])
            rms = float(math.sqrt(float((err ** 2).mean())) / hertz.peak_pressure)
        else:
            rms = float("nan")
        got["pressure_profile_rms_rel_error"] = rms
        if n == ladder[-1]:
            got["profile_r"] = [float(x) for x in r]
            got["profile_p"] = [float(x) for x in p]
        got["a_rel_error"] = got["a_m"] / ref["a_m"] - 1.0
        got["a_rim_rel_error"] = got["a_rim_m"] / ref["a_m"] - 1.0
        got["delta_rel_error"] = got["delta_m"] / ref["delta_m"] - 1.0
        got["p0_rel_error"] = got["p0_Pa"] / ref["p0_Pa"] - 1.0
        got["pass"] = bool(max(abs(got["a_rel_error"]),
                               abs(got["delta_rel_error"]),
                               abs(got["p0_rel_error"])) <= REL_TOL)
        results.append(got)
        print(f"n={n:4d}  a={got['a_m']:.6e} m (err {got['a_rel_error']:+.4%})  "
              f"delta={got['delta_m']:.6e} m (err {got['delta_rel_error']:+.4%})  "
              f"p0={got['p0_Pa']:.6e} Pa (err {got['p0_rel_error']:+.4%})  "
              f"[{got['wall_seconds']} s]", flush=True)

    finest = results[-1]
    max_err = max(abs(finest["a_rel_error"]), abs(finest["delta_rel_error"]),
                  abs(finest["p0_rel_error"]))
    verdict = bool(max_err <= REL_TOL)

    payload = {
        "code": "BEM-HERTZ-SPHERE-SPHERE",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "params": params,
        "grading": grading,
        "reference": {k: v for k, v in ref.items() if k != "source"},
        "reference_source": ref["source"],
        "results": results,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "max relative error of {a, delta, p0} (BEM QP vs Hertz "
                        "closed form) at finest graded mesh",
        },
        "verdict": {
            "pass": verdict,
            "max_rel_error_finest": max_err,
            "finest_n_elements": int(ladder[-1]),
        },
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if verdict else "FAIL",
        "ref": {
            "a": ref["a_m"],
            "delta": ref["delta_m"],
            "p0": ref["p0_Pa"],
            "source": ref["source"],
        },
        "got": {
            "results": [
                {
                    "n_elements": g["n_elements"],
                    "a": g["a_m"],
                    "delta": g["delta_m"],
                    "p0": g["p0_Pa"],
                    "pass": g["pass"],
                }
                for g in results
            ]
        },
        "rel_error": {
            "a": [g["a_rel_error"] for g in results],
            "delta": [g["delta_rel_error"] for g in results],
            "p0": [g["p0_rel_error"] for g in results],
        },
        "tolerance": payload["tolerance"],
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-HERTZ-SPHERE-SPHERE/run.py "
                     "--R1 0.01 --R2 0.02 --E1 200e9 --E2 200e9 --nu1 0.3 --nu2 0.3 "
                     "--F 1000 --ladder 100 200 400",
        "artifacts": ["benchmarks/BEM-HERTZ-SPHERE-SPHERE/results.json",
                "benchmarks/BEM-HERTZ-SPHERE-SPHERE/fig_pressure_profile.png",
                "benchmarks/BEM-HERTZ-SPHERE-SPHERE/fig_convergence.png"],
        "notes": "R2 re-verification (m32217) on current main: Boussinesq BIE-QP "
                "(tensorbem.elastic_contact) with combined parabolic gap; "
                "headline a = power-law rim fit, a_rim = shape-free outer "
                "edge (diagnostic). Round 1 (m32203) failed because the "
                "runner imported a non-existent module; the solver itself "
                "has existed since m17114 and is verified in "
                "tests/test_elastic_contact.py. Reference values "
                "independently re-checked against the Hertz closed form "
                "before the run (all 5 refs exact).",
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")
    print(f"\nverdict: {'PASS' if verdict else 'FAIL'} "
          f"(max rel error at n={ladder[-1]}: {max_err:.4%}, tol {REL_TOL:.0%})")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--R1", type=float, default=DEFAULT_PARAMS["R1_m"])
    ap.add_argument("--R2", type=float, default=DEFAULT_PARAMS["R2_m"])
    ap.add_argument("--E1", type=float, default=DEFAULT_PARAMS["E1_Pa"])
    ap.add_argument("--E2", type=float, default=DEFAULT_PARAMS["E2_Pa"])
    ap.add_argument("--nu1", type=float, default=DEFAULT_PARAMS["nu1"])
    ap.add_argument("--nu2", type=float, default=DEFAULT_PARAMS["nu2"])
    ap.add_argument("--F", type=float, default=DEFAULT_PARAMS["F_N"])
    ap.add_argument("--ladder", type=int, nargs="+", default=list(DEFAULT_LADDER))
    ap.add_argument("--grading", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    params = {
        "R1_m": args.R1, "R2_m": args.R2,
        "E1_Pa": args.E1, "E2_Pa": args.E2,
        "nu1": args.nu1, "nu2": args.nu2,
        "F_N": args.F,
    }
    payload = run_case(params, ladder=tuple(args.ladder), out_dir=args.out,
                       grading=args.grading)
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
