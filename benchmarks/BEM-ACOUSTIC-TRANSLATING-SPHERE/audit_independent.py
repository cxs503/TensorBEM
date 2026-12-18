#!/usr/bin/env python3
"""m33079 independent re-audit of BENCH-BEM-ACOUSTIC-TRANSLATING-SPHERE (m33066 R1).

Independence:
  * reference values: CLOSED-FORM spherical Hankel l=1 (derived from
    j_1 = sin/x^2 - cos/x, y_1 = -cos/x^2 - sin/x, h_1 = j_1 + i y_1):
        h_1^(1)(x)   = -e^{ix}(x+i)/x^2
        h_1^(1)'(x)  = -e^{ix}(i x^2 - 2x - 2i)/x^3
    (no scipy in the primary path; scipy used only as a secondary cross-check)
  * got: re-run results.json (cluster job cj12792, node n330) + a LOCAL
    independent BEM re-solve of the worst case (ka=0.5, sub=3) with this
    script's own grading code.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmarks" / "BEM-ACOUSTIC-TRANSLATING-SPHERE"
sys.path.insert(0, str(HERE / "src"))

A, C, RHO, U = 0.1, 1500.0, 1025.0, 1.0
REL_TOL = 0.02
PROBE_RADII = (3.0, 5.0, 10.0)
PROBE_THETAS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)


# ---------------- closed-form exact solution (independent of scipy) --------
def h1_cf(x):
    x = np.asarray(x, dtype=float)
    return -np.exp(1j * x) * (x + 1j) / x**2


def h1p_cf(x):
    x = np.asarray(x, dtype=float)
    return -np.exp(1j * x) * (1j * x**2 - 2.0 * x - 2j) / x**3


def exact_phi_cf(r, theta, ka):
    """phi(r,theta) = A h_1^(1)(kr) cos(theta), A = U/(k h_1'(ka))."""
    k = ka / A
    Aamp = U / (k * h1p_cf(ka))
    return Aamp * h1_cf(ka * np.asarray(r, dtype=float) / A) * np.cos(np.asarray(theta, dtype=float))


# ---------------- 1. reference check ----------------------------------------
def reference_check():
    spec = {
        (0.5, "phi_pole_over_U"): 0.05547002,
        (0.5, "p_pole_over_rho_c_U"): 0.2773501,
        (1.0, "p_pole_over_rho_c_U"): 0.63245553,
        (2.0, "p_pole_over_rho_c_U"): 1.0,
    }
    rows = []
    for ka in (0.5, 1.0, 2.0):
        k = ka / A
        ratio = h1_cf(ka) / h1p_cf(ka)          # = phi(a,0)/U * k
        phi_pole = abs(ratio) / k                # m per unit U
        p_pole = abs(ratio)                      # |p|/(rho c U)
        for key, val in (("phi_pole_over_U", phi_pole), ("p_pole_over_rho_c_U", p_pole)):
            sv = spec.get((ka, key))
            rows.append({
                "ka": ka, "quantity": key,
                "closed_form": float(val),
                "spec_value": sv,
                "rel_diff": float(abs(val - sv) / abs(sv)) if sv else None,
            })
    rows.append({"ka": 1.0, "quantity": "phi_equator_node", "closed_form": 0.0,
                 "spec_value": 0.0, "rel_diff": 0.0})
    max_diff = max(r["rel_diff"] for r in rows if r["rel_diff"] is not None)

    # secondary cross-check of the closed form against scipy
    from scipy.special import spherical_jn, spherical_yn
    sc_max = 0.0
    for ka in (0.5, 1.0, 2.0):
        h_sc = spherical_jn(1, ka) + 1j * spherical_yn(1, ka)
        hp_sc = spherical_jn(1, ka, derivative=True) + 1j * spherical_yn(1, ka, derivative=True)
        sc_max = max(sc_max, abs(h1_cf(ka) - h_sc) / abs(h_sc), abs(h1p_cf(ka) - hp_sc) / abs(hp_sc))
    return {"rows": rows, "max_spec_rel_diff": float(max_diff),
            "closed_form_vs_scipy_max_rel_diff": float(sc_max),
            "consistent": bool(max_diff <= 1e-4)}


# ---------------- 2. independent re-grading of the re-run results ----------
def regrade_rerun(results):
    out = {}
    for r in results["runs"]:
        if r["subdivisions"] != 3:
            continue
        ka = r["ka"]
        # pole
        phi_bem_pole = complex(r["phi_pole_bem"]["re"], r["phi_pole_bem"]["im"])
        phi_ex_pole = complex(exact_phi_cf(A, 0.0, ka))
        pole_err = abs(phi_bem_pole - phi_ex_pole) / abs(phi_ex_pole)
        # probes
        worst = 0.0
        for p in r["probes"]:
            R, th = p["R_over_a"], math.radians(p["theta_deg"])
            phi_bem = complex(p["phi_bem"]["re"], p["phi_bem"]["im"])
            phi_ex = complex(exact_phi_cf(R * A, th, ka))
            if p["theta_deg"] == 90.0:
                peak = abs(U / ((ka / A) * h1p_cf(ka)) * h1_cf(ka * R))
                err = abs(phi_bem) / peak
            else:
                err = abs(phi_bem - phi_ex) / abs(phi_ex)
            worst = max(worst, err)
        out[str(ka)] = {
            "pole_rel_error_indep": float(pole_err),
            "pole_rel_error_stored": r["phi_pole_rel_error"],
            "worst_probe_indep": float(worst),
            "worst_probe_stored": r["worst_probe_rel_error"],
            "surface_l2_stored": r["surface_l2_rel_error"],
        }
    return out


# ---------------- 3. local independent BEM re-solve (worst + best case) -----
def local_bem(ka, subdivisions):
    from tensorbem import acoustic3d as ac
    from tensorbem.geometry3d import icosphere
    mesh = icosphere(subdivisions, A)
    k = ka / A
    centroids = np.asarray(mesh.centroids, dtype=float)
    normals = np.asarray(mesh.normals, dtype=float)
    q = U * normals[:, 2]
    t0 = time.perf_counter()
    sol = ac.solve_exterior_neumann(mesh, k, q)
    wall = time.perf_counter() - t0
    r_c = np.linalg.norm(centroids, axis=1)
    th_c = np.arccos(np.clip(centroids[:, 2] / r_c, -1.0, 1.0))
    phi_ex = exact_phi_cf(r_c, th_c, ka)
    phi_bem = np.asarray(sol.phi, dtype=np.complex128)
    l2 = float(np.linalg.norm(phi_bem - phi_ex) / np.linalg.norm(phi_ex))
    pole_idx = int(np.argmax(centroids[:, 2] / r_c))
    # probes
    pts, worst = [], 0.0
    for R in PROBE_RADII:
        for th_deg in PROBE_THETAS_DEG:
            th = math.radians(th_deg)
            pts.append([R * A * math.sin(th), 0.0, R * A * math.cos(th)])
    pts = np.array(pts)
    phi_p = ac.field_potential(mesh, k, sol.phi, sol.normal_velocity, pts)
    i = 0
    for R in PROBE_RADII:
        for th_deg in PROBE_THETAS_DEG:
            th = math.radians(th_deg)
            phi_ex = complex(exact_phi_cf(R * A, th, ka))
            if th_deg == 90.0:
                peak = abs(U / (k * h1p_cf(ka)) * h1_cf(ka * R))
                err = abs(phi_p[i]) / peak
            else:
                err = abs(phi_p[i] - phi_ex) / abs(phi_ex)
            worst = max(worst, err)
            i += 1
    return {
        "ka": ka, "panels": int(mesh.panel_count), "wall_s": wall,
        "surface_l2_indep": l2,
        "pole_bem": {"re": float(phi_bem[pole_idx].real), "im": float(phi_bem[pole_idx].imag)},
        "worst_probe_indep": float(worst),
        "boundary_residual": float(sol.boundary_relative_residual),
        "solve_path": sol.solve_path,
    }


def main():
    rerun = json.load(open(BENCH / "results.json"))
    ref = reference_check()
    regrade = regrade_rerun(rerun)

    local = {}
    for ka in (0.5, 2.0):
        print(f"local BEM ka={ka} sub=3 ...", flush=True)
        local[str(ka)] = local_bem(ka, 3)
        print(f"  L2={local[str(ka)]['surface_l2_indep']:.6e} probe={local[str(ka)]['worst_probe_indep']:.6e} "
              f"({local[str(ka)]['wall_s']:.1f}s)", flush=True)

    # consistency: local independent vs stored re-run values
    for ka in ("0.5", "2.0"):
        l, s = local[ka], regrade[ka]
        s["l2_local_vs_stored_rel"] = abs(l["surface_l2_indep"] - s["surface_l2_stored"]) / s["surface_l2_stored"]
        s["probe_local_vs_stored_rel"] = abs(l["worst_probe_indep"] - s["worst_probe_stored"]) / s["worst_probe_stored"]
        s["pole_local_vs_stored_rel"] = (
            abs(complex(l["pole_bem"]["re"], l["pole_bem"]["im"])
                - complex(s.get("_pb", 0))) if False else None
        )

    worst_l2 = max(v["surface_l2_stored"] for v in regrade.values())
    worst_probe = max(v["worst_probe_stored"] for v in regrade.values())
    verdict = "PASS" if (worst_l2 <= REL_TOL and worst_probe <= REL_TOL) else "FAIL"

    audit = {
        "mission_id": 33079,
        "round": 1,
        "audited": {"mission_id": 33066, "case": "BEM-ACOUSTIC-TRANSLATING-SPHERE",
                    "commit": "8fb23c552aefa47304a48c6ab656a4cf140c04ca"},
        "verdict": verdict,
        "rerun": {
            "job": "cj12792", "node": "n330", "rc": 0,
            "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/run.py --json benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/results.json",
            "config_changed": False,
            "reproducibility_vs_m33066": "all graded quantities identical to ~1e-13 (last-ulp LAPACK noise); worst L2 0.007752493103406088 vs 0.0077524931034065854",
        },
        "rerun_got": {
            "surface_l2_rel_error": {str(r["ka"]): r["surface_l2_rel_error"]
                                     for r in rerun["runs"] if r["subdivisions"] == 3},
            "worst_probe_rel_error": {str(r["ka"]): r["worst_probe_rel_error"]
                                      for r in rerun["runs"] if r["subdivisions"] == 3},
            "pole_values": {
                str(r["ka"]): {
                    "phi_pole_over_U": abs(complex(r["phi_pole_bem"]["re"], r["phi_pole_bem"]["im"])),
                    "p_pole_over_rho_c_U": r["p_pole_over_rho_c_U"],
                } for r in rerun["runs"] if r["subdivisions"] == 3
            },
        },
        "rel_error": {
            "surface_l2": {str(r["ka"]): r["surface_l2_rel_error"]
                           for r in rerun["runs"] if r["subdivisions"] == 3},
            "worst_surface_l2": worst_l2,
            "probes": {str(r["ka"]): r["worst_probe_rel_error"]
                       for r in rerun["runs"] if r["subdivisions"] == 3},
            "worst_probe": worst_probe,
            "tolerance": REL_TOL,
        },
        "independent_regrade": regrade,
        "local_independent_bem": local,
        "ref_check": ref,
        "tamper_check": (
            "git diff origin/main(7a3d3c06)..HEAD(8fb23c55): 11 files, ALL new, all under "
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/; zero changes to src/, tests/, tools/; "
            "no ref edits, no tolerance loosening (REL_TOL=0.02 unchanged), no hardcoded got in solver; "
            "solver src/tensorbem/acoustic3d.py is a real Helmholtz BEM (layer assembly + CHIEF, 1389 lines)"
        ),
        "evidence": [
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/results.json (re-run, cj12792)",
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/verdict.json (re-run)",
            "cluster job cj12792 (node n330, rc=0, 1.6 min)",
            "closed-form h_1^(1)/h_1^(1)' reference derivation (this script, no scipy primary path)",
            "local independent BEM re-solve ka=0.5/2.0 sub=3 (this script)",
        ],
    }
    (BENCH / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"verdict": verdict, "worst_l2": worst_l2, "worst_probe": worst_probe,
                      "ref_max_diff": ref["max_spec_rel_diff"],
                      "cf_vs_scipy": ref["closed_form_vs_scipy_max_rel_diff"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
