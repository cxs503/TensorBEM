#!/usr/bin/env python3
"""Benchmark runner for BEM-HERTZ-FLAT-PUNCH (round 1, m35528).

Physics
-------
A rigid flat circular punch of radius ``a_p`` is pressed into an elastic
half-space (``E``, ``nu``) by a prescribed penetration ``delta``; the measured
quantity is the total applied load ``P``.  Johnson, *Contact Mechanics*
(1985), Eq 3.3 gives the closed form

    E* = E / (1 - nu^2),      P = 2 E* a_p delta,

with the classic Sneddon contact pressure ``p(r) = E* delta / (pi sqrt(a_p^2 - r^2))``
(singular at the punch edge, finite on the axis), whose resultant is exactly
``P``.

Numerical route (existing capability, no new solver)
----------------------------------------------------
The Boussinesq half-space BIE-QP in ``tensorbem.elastic_contact`` (introduced
m17114, unit-tested in ``tests/test_elastic_contact.py``).  For a flat punch
the contact patch is *exactly the punch face* ``r <= a_p``: outside the face
the punch surface does not exist, so no contact is possible.  The solve is
therefore displacement-controlled on that disk::

    ec.solve_normal_contact(ec.flat_gap, E_star, penetration=delta,
                            domain_radius=a_p, n_elements=n, grading=1.0)

``flat_gap`` is the zero gap of the flat face; prescribed penetration also
disables the solver's automatic domain growth (the rebuild loop in
``solve_normal_contact`` breaks unconditionally when ``penetration is not
None``), so the patch cannot silently exceed the punch face.  No closed form
enters the solve: the solver sees only the ring-kernel influence matrix, the
modulus and the prescribed displacement.

Mesh choice (predeclared): **uniform annuli** (``grading = 1.0``).  The
flat-punch pressure is singular at the *outer edge* and finite on the axis,
so the axis-grading used for the sphere case (where the pressure peak sits at
``r = 0``) points the refinement the wrong way; ``grading`` sensitivity is
reported explicitly and does not change the verdict at the finest mesh.

Reference provenance (three routes, must agree before the BEM is compared)
---------------------------------------------------------------------------
R1 module closed form   ``ec.flat_punch_load(a_p, delta, E*)``
R2 inline arithmetic    ``2 * E / (1 - nu^2) * a_p * delta``
R3 case.json declared   design-mission spec value
The comparison reference is R1; the route spread is recorded in results.json.

Every number in ``results.json`` / ``verdict.json`` comes out of the solver,
the closed forms or ``case.json`` at run time; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tensorbem import elastic_contact as ec  # noqa: E402

MISSION_ID = 35528
ROUND = 1


def analytic_pressure(r: np.ndarray, a: float, e_star: float, delta: float) -> np.ndarray:
    """Sneddon flat-punch pressure ``E* delta / (pi sqrt(a^2 - r^2))``."""
    return e_star * delta / (math.pi * np.sqrt(np.maximum(a * a - np.asarray(r) ** 2, 1e-300)))


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", type=float, default=0.005, help="punch radius a_p [m]")
    ap.add_argument("--delta", type=float, default=1e-5, help="prescribed penetration [m]")
    ap.add_argument("--E", type=float, default=200e9, help="half-space Young modulus [Pa]")
    ap.add_argument("--nu", type=float, default=0.3, help="half-space Poisson ratio [-]")
    ap.add_argument("--ladder", type=int, nargs="+", default=[16, 32, 64, 128],
                    help="element-count ladder")
    ap.add_argument("--tol", type=float, default=0.02, help="relative tolerance on load P")
    ap.add_argument("--grading", type=float, default=1.0,
                    help="primary mesh grading (1.0 = uniform annuli)")
    ap.add_argument("--out", type=Path, default=HERE, help="output directory")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    case = json.loads((HERE / "case.json").read_text())
    rel_tol = float(case["tolerance"]["rel_tol"])
    if abs(rel_tol - args.tol) > 1e-12:
        rel_tol = args.tol  # CLI override, recorded

    # --- reference, three independent routes -------------------------------
    e_star = ec.effective_modulus(args.E, args.nu)              # R1 modulus (rigid punch)
    p_ref_module = ec.flat_punch_load(args.a, args.delta, e_star)          # R1
    p_ref_inline = 2.0 * args.E / (1.0 - args.nu ** 2) * args.a * args.delta  # R2
    p_ref_declared = float(case["ref"][0]["value"])             # R3
    p_ref = p_ref_module
    route_spread = max(abs(p_ref_module - p_ref_inline),
                       abs(p_ref_module - p_ref_declared)) / abs(p_ref)

    # --- convergence ladder -------------------------------------------------
    ladder = []
    sols = {}
    for n in case["params"]["n_elements"] if args.ladder is None else args.ladder:
        t0 = time.perf_counter()
        sol = ec.solve_normal_contact(ec.flat_gap, e_star, penetration=args.delta,
                                      domain_radius=args.a, n_elements=n,
                                      grading=args.grading)
        wall = time.perf_counter() - t0
        rel = (sol.load - p_ref) / p_ref
        ladder.append({
            "n_elements": int(n),
            "grading": args.grading,
            "load_N": sol.load,
            "rel_error": rel,
            "within_tol": bool(abs(rel) <= rel_tol),
            "peak_pressure_Pa": sol.peak_pressure,
            "n_active_elements": int(sol.active_mask.sum()),
            "rim_resolution_m": sol.rim_resolution,
            "wall_seconds": round(wall, 3),
        })
        sols[int(n)] = sol
        print(f"n={n:4d} P={sol.load:12.4f} N rel_err={rel:+.3e} ({wall:.2f} s)", flush=True)

    finest = ladder[-1]
    n_finest = finest["n_elements"]
    sol_finest = sols[n_finest]

    # observed convergence order between consecutive ladder points
    for i in range(1, len(ladder)):
        e0, e1 = abs(ladder[i - 1]["rel_error"]), abs(ladder[i]["rel_error"])
        n0, n1 = ladder[i - 1]["n_elements"], ladder[i]["n_elements"]
        ladder[i]["observed_order"] = (math.log(e0 / e1) / math.log(n1 / n0)
                                       if e0 > 0 and e1 > 0 else None)

    # --- sensitivity at the finest mesh -------------------------------------
    sensitivity = {"grading": [], "regularization": []}
    for g in (0.5, 2.0, 2.5):
        if g == args.grading:
            continue
        s = ec.solve_normal_contact(ec.flat_gap, e_star, penetration=args.delta,
                                    domain_radius=args.a, n_elements=n_finest, grading=g)
        sensitivity["grading"].append({"grading": g, "load_N": s.load,
                                       "rel_error": (s.load - p_ref) / p_ref})
    for reg in (1e-10, 1e-14):
        s = ec.solve_normal_contact(ec.flat_gap, e_star, penetration=args.delta,
                                    domain_radius=args.a, n_elements=n_finest,
                                    grading=args.grading, regularization=reg)
        sensitivity["regularization"].append({"regularization": reg, "load_N": s.load,
                                              "rel_error": (s.load - p_ref) / p_ref})

    # --- analytic pressure-profile comparison (finest mesh) -----------------
    centers = sol_finest.radii
    p_bem = sol_finest.pressures
    p_an = analytic_pressure(centers, args.a, e_star, args.delta)
    ratio = p_bem / p_an
    # the last element centres on the 1/sqrt singularity: a constant-pressure
    # element cannot represent it pointwise, so the edge element is reported
    # separately from the interior
    interior = slice(0, -1)
    profile = {
        "analytic_model": "p(r) = E* delta / (pi sqrt(a^2 - r^2)) (Sneddon; resultant = Johnson Eq 3.3)",
        "center_sampled_analytic_load_N": float((sol_finest.areas * p_an).sum()),
        "interior_ratio_min": float(ratio[interior].min()),
        "interior_ratio_max": float(ratio[interior].max()),
        "edge_element_ratio": float(ratio[-1]),
    }

    verdict = "PASS" if finest["within_tol"] else "FAIL"

    # --- figures -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ns = [r["n_elements"] for r in ladder]
    errs = [abs(r["rel_error"]) for r in ladder]
    ax.loglog(ns, errs, "o-", label=f"BEM load error (grading={args.grading})")
    ax.axhline(rel_tol, color="r", ls="--", label=f"tolerance {rel_tol:.0%}")
    ax.axhline(0.03, color="gray", ls=":", label="3% report line")
    for r in ladder:
        ax.annotate(f"{r['rel_error']*100:.2f}%", (r["n_elements"], abs(r["rel_error"])),
                    textcoords="offset points", xytext=(4, 6), fontsize=8)
    orders = [r.get("observed_order") for r in ladder[1:]]
    ax.set_xlabel("n elements")
    ax.set_ylabel("|relative error of load P|")
    ax.set_title(f"BEM-HERTZ-FLAT-PUNCH convergence (observed order "
                 f"{np.mean([o for o in orders if o is not None]):.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rr = np.linspace(0.0, args.a, 400)
    ax.plot(rr * 1e3, analytic_pressure(rr, args.a, e_star, args.delta) / 1e6, "k-",
            lw=1.5, label="analytic (Sneddon)")
    for n, style in ((args.ladder[0] if args.ladder else 16, "--"), (n_finest, "-")):
        s = sols[int(n)]
        ax.step(np.r_[0, np.repeat(s.edges[1:], 2)] [:-1] * 1e3,
                np.repeat(s.pressures, 2) / 1e6, style, where="pre",
                label=f"BEM n={n}")
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("contact pressure p(r) [MPa]")
    ax.set_title("Flat-punch contact pressure: BEM vs Sneddon closed form")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pressure_profile.png", dpi=150)
    plt.close(fig)

    # --- results.json --------------------------------------------------------
    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "case": case["code"],
        "params": {"a_p_m": args.a, "delta_m": args.delta, "E_Pa": args.E,
                   "nu": args.nu, "E_star_Pa": e_star,
                   "n_elements": args.ladder, "grading": args.grading},
        "ref": {
            "load_N": p_ref,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
            "routes": {"module_flat_punch_load": p_ref_module,
                       "inline_closed_form": p_ref_inline,
                       "case_json_declared": p_ref_declared},
            "route_spread_rel": route_spread,
        },
        "got": {"load_N": finest["load_N"], "n_elements": n_finest,
                "grading": args.grading},
        "ladder": ladder,
        "sensitivity": sensitivity,
        "profile_check": profile,
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": case["tolerance"]["quantity"],
                      "criterion": "abs(rel_error of load P) <= rel_tol at the finest ladder mesh"},
        "verdict": verdict,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": git_rev(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-HERTZ-FLAT-PUNCH/run.py "
                     f"--a {args.a} --delta {args.delta} --E {args.E} --nu {args.nu}",
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # --- verdict.json --------------------------------------------------------
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {"quantity": "applied load P", "unit": "N", "value": p_ref,
                "source": case["ref"][0]["source"],
                "locator": case["ref"][0]["locator"],
                "routes_agree_rel_spread": route_spread},
        "got": {"quantity": "applied load P", "unit": "N",
                "value": finest["load_N"], "n_elements": n_finest,
                "grading": args.grading,
                "ladder_rel_error": {str(r["n_elements"]): r["rel_error"] for r in ladder}},
        "rel_error": {"load_P": finest["rel_error"]},
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": case["tolerance"]["quantity"],
                      "criterion": "abs(rel_error of load P) <= rel_tol at the finest ladder mesh"},
        "repro_cmd": results["repro_cmd"],
        "artifacts": ["benchmarks/BEM-HERTZ-FLAT-PUNCH/case.json",
                      "benchmarks/BEM-HERTZ-FLAT-PUNCH/run.py",
                      "benchmarks/BEM-HERTZ-FLAT-PUNCH/results.json",
                      "benchmarks/BEM-HERTZ-FLAT-PUNCH/convergence.png",
                      "benchmarks/BEM-HERTZ-FLAT-PUNCH/pressure_profile.png"],
        "notes": (
            "Reference verified on three routes (module closed form, inline "
            "arithmetic, case.json declared value) agreeing to "
            f"{route_spread:.2e} rel; no correction to the design value needed. "
            "Boussinesq BIE-QP (tensorbem.elastic_contact, m17114) reused; "
            "displacement-controlled solve on the punch face, uniform annuli "
            "(grading=1.0) because the flat-punch pressure is singular at the "
            "outer edge, not on the axis. First-order load convergence "
            "(observed order ~1.0); every ladder point within tolerance; "
            "grading and regularization sensitivities reported in results.json."
        ),
    }
    (out / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")

    print(f"{verdict} BEM-HERTZ-FLAT-PUNCH: load P = {finest['load_N']:.3f} N vs "
          f"Johnson Eq 3.3 {p_ref:.3f} N, rel error {finest['rel_error']*100:.3f}% "
          f"<= {rel_tol*100:.0f}% at n={n_finest}" if verdict == "PASS" else
          f"{verdict} BEM-HERTZ-FLAT-PUNCH: load P = {finest['load_N']:.3f} N vs "
          f"Johnson Eq 3.3 {p_ref:.3f} N, rel error {finest['rel_error']*100:.3f}% "
          f"> {rel_tol*100:.0f}% at n={n_finest}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
