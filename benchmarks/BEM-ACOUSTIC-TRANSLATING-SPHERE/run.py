#!/usr/bin/env python3
"""BEM-ACOUSTIC-TRANSLATING-SPHERE -- acoustic dipole radiation from a translating sphere.

A rigid sphere of radius ``a`` in unbounded seawater oscillates harmonically
with velocity ``U`` along ``z`` (time convention ``exp(-i*omega*t)``).  The
prescribed normal velocity on the surface is the Neumann data

    dphi/dr = U cos(theta)   on r = a,

and the exact exterior solution of the 3-D Helmholtz problem is the pure
``l = 1`` spherical multipole

    phi(r, theta) = A h_1^(1)(k r) cos(theta),
    A = U / (k h_1^(1)'(k a)),

so that ``dphi/dr = U cos(theta)`` at ``r = a`` and the field is outgoing.
The monopole (pulsating) channel is covered by BEM-ACOUSTIC-SPHERE-PULSATING;
this case exercises the ``l = 1`` channel and the equatorial directivity node
(``cos(90 deg) = 0``).

Graded quantities (tolerance ``rel_tol = 0.02``)
-------------------------------------------------
* **surface**: relative L2 error of the complex surface potential
  ``phi(a, theta)`` (BEM panel values vs exact at the same centroids) at
  1280 panels (icosphere subdivisions = 3), worst over ka in {0.5, 1.0, 2.0};
* **probes**: relative error of ``phi`` at exterior probes
  ``r in {3a, 5a, 10a}``, ``theta in {0, 45, 90, 135, 180} deg`` via
  ``field_potential``.  At the equatorial node the exact value is exactly
  zero, so the relative error is undefined there; the predeclared rule is
  ``|phi_bem| <= rel_tol * |A h_1^(1)(k r)|`` (the node must stay within 2%
  of the peak amplitude at that radius).

Reference check (step 0 of the mission)
---------------------------------------
The spec reference values are recomputed independently from
``scipy.special.spherical_jn/spherical_yn`` and compared in
``results.json["reference_check"]``; any discrepancy is reported in
``verdict.json["notes"]``.

Reproduce (one click, from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/run.py \
        --json benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem import acoustic3d as ac  # noqa: E402
from tensorbem.geometry3d import icosphere  # noqa: E402

MISSION_ID = 33066
ROUND = 1
REL_TOL = 0.02
PROBE_RADII = (3.0, 5.0, 10.0)  # in units of a
PROBE_THETAS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)


def _json_default(obj):
    if isinstance(obj, (complex, np.complex128)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def h1(x):
    """Outgoing spherical Hankel function of order 1, h_1^(1)(x) (scalar or array)."""
    return spherical_jn(1, x) + 1j * spherical_yn(1, x)


def h1_prime(x):
    """d/dx h_1^(1)(x) (scalar or array)."""
    return spherical_jn(1, x, derivative=True) + 1j * spherical_yn(1, x, derivative=True)


def dipole_amplitude(ka: float, U: float, k: float) -> complex:
    """A = U / (k h_1^(1)'(k a)) of the exact translating-sphere solution."""
    return complex(U) / (k * h1_prime(ka))


def exact_phi(r: np.ndarray | float, theta: np.ndarray | float, ka: float, a: float, U: float):
    """Exact phi(r, theta) = A h_1^(1)(k r) cos(theta) (vectorised)."""
    k = ka / a
    A = dipole_amplitude(ka, U, k)
    return A * h1(ka * np.asarray(r, dtype=float) / a) * np.cos(np.asarray(theta, dtype=float))


def probe_points(a: float) -> tuple[np.ndarray, list[dict]]:
    """Return probe coordinates (azimuth 0) and their (R, theta_deg) labels."""
    pts = []
    labels = []
    for R in PROBE_RADII:
        for th_deg in PROBE_THETAS_DEG:
            th = math.radians(th_deg)
            pts.append([R * a * math.sin(th), 0.0, R * a * math.cos(th)])
            labels.append({"R_over_a": R, "theta_deg": th_deg})
    return np.array(pts, dtype=float), labels


def run_ka(
    ka: float,
    a: float,
    c: float,
    rho: float,
    U: float,
    subdivisions: int,
) -> dict:
    """One (ka, mesh): solve the BEM and grade surface L2 + probe errors."""
    mesh = icosphere(subdivisions, a)
    k = ka / a
    centroids = np.asarray(mesh.centroids, dtype=float)
    normals = np.asarray(mesh.normals, dtype=float)

    # Neumann data: rigid-body translation along z -> normal velocity
    # q = U * (n . zhat) on each flat panel (exact for the faceted surface).
    q = U * normals[:, 2]

    t0 = time.perf_counter()
    sol = ac.solve_exterior_neumann(mesh, k, q)
    solve_wall = time.perf_counter() - t0

    # ---- surface: relative L2 error of the complex potential --------------
    r_c = np.linalg.norm(centroids, axis=1)
    theta_c = np.arccos(np.clip(centroids[:, 2] / r_c, -1.0, 1.0))
    phi_exact_surf = exact_phi(r_c, theta_c, ka, a, U)
    phi_bem_surf = np.asarray(sol.phi, dtype=np.complex128)
    l2_err = float(
        np.linalg.norm(phi_bem_surf - phi_exact_surf) / np.linalg.norm(phi_exact_surf)
    )

    # pole value (theta=0) for the reference cross-check
    phi_pole_bem = float(np.max(np.abs(phi_bem_surf)))  # pole panel is the max
    # find the panel closest to the north pole
    pole_idx = int(np.argmax(centroids[:, 2] / r_c))
    phi_pole_bem = complex(phi_bem_surf[pole_idx])
    phi_pole_exact = complex(exact_phi(a, 0.0, ka, a, U))

    # ---- probes: exterior field via the representation formula -----------
    pts, labels = probe_points(a)
    phi_probe_bem = ac.field_potential(mesh, k, sol.phi, sol.normal_velocity, pts)
    probe_rows = []
    worst_probe = 0.0
    for i, lab in enumerate(labels):
        R = lab["R_over_a"]
        th = math.radians(lab["theta_deg"])
        phi_exact = complex(exact_phi(R * a, th, ka, a, U))
        peak = abs(dipole_amplitude(ka, U, k) * h1(ka * R))  # |A h1(ka R)|
        if lab["theta_deg"] == 90.0:
            # equatorial node: exact value is 0 -> predeclared absolute rule
            err = abs(phi_probe_bem[i]) / peak
            node = True
        else:
            err = abs(phi_probe_bem[i] - phi_exact) / abs(phi_exact)
            node = False
        worst_probe = max(worst_probe, err)
        probe_rows.append(
            {
                "R_over_a": R,
                "theta_deg": lab["theta_deg"],
                "node": node,
                "phi_bem": {"re": float(phi_probe_bem[i].real), "im": float(phi_probe_bem[i].imag)},
                "phi_exact": {"re": float(phi_exact.real), "im": float(phi_exact.imag)},
                "rel_error": float(err),
                "pass": bool(err <= REL_TOL),
            }
        )

    # pressure cross-check at the pole: |p|/(rho c U) = k |phi_pole|/U
    p_pole_norm = float(k * abs(phi_pole_bem) / U)
    p_pole_ref = float(abs(h1(ka) / h1_prime(ka)))

    return {
        "ka": ka,
        "subdivisions": subdivisions,
        "panel_count": int(mesh.panel_count),
        "k_rad_m": k,
        "frequency_hz": k * c / (2.0 * math.pi),
        "solve_wall_s": solve_wall,
        "solve_path": sol.solve_path,
        "boundary_relative_residual": float(sol.boundary_relative_residual),
        "chief_relative_residual": float(sol.chief_relative_residual),
        "surface_l2_rel_error": l2_err,
        "surface_l2_pass": bool(l2_err <= REL_TOL),
        "phi_pole_bem": {"re": float(phi_pole_bem.real), "im": float(phi_pole_bem.imag)},
        "phi_pole_exact": {"re": float(phi_pole_exact.real), "im": float(phi_pole_exact.imag)},
        "phi_pole_rel_error": float(abs(phi_pole_bem - phi_pole_exact) / abs(phi_pole_exact)),
        "p_pole_over_rho_c_U": p_pole_norm,
        "p_pole_ref": p_pole_ref,
        "worst_probe_rel_error": worst_probe,
        "probes": probe_rows,
    }


def reference_check(a: float, U: float) -> dict:
    """Independently recompute the spec reference values (scipy) and compare."""
    rows = []
    spec = {
        (0.5, "phi_pole_over_U"): 0.05547002,
        (0.5, "p_pole_over_rho_c_U"): 0.2773501,
        (1.0, "p_pole_over_rho_c_U"): 0.63245553,
        (2.0, "p_pole_over_rho_c_U"): 1.0,
    }
    for ka in (0.5, 1.0, 2.0):
        k = ka / a
        ratio = h1(ka) / h1_prime(ka)  # phi(a,0)/U * k
        phi_pole = ratio / k  # m per unit U
        p_pole = abs(ratio)
        for key, val in (
            ("phi_pole_over_U", abs(phi_pole)),
            ("p_pole_over_rho_c_U", p_pole),
        ):
            spec_val = spec.get((ka, key))
            rows.append(
                {
                    "ka": ka,
                    "quantity": key,
                    "computed": float(val),
                    "spec_value": spec_val,
                    "spec_rel_diff": (
                        float(abs(val - spec_val) / abs(spec_val)) if spec_val is not None else None
                    ),
                }
            )
    # equatorial node is exactly 0 by symmetry (cos 90 deg = 0)
    rows.append(
        {
            "ka": 1.0,
            "quantity": "phi_equator_node",
            "computed": 0.0,
            "spec_value": 0.0,
            "spec_rel_diff": 0.0,
        }
    )
    max_diff = max(r["spec_rel_diff"] for r in rows if r["spec_rel_diff"] is not None)
    return {
        "rows": rows,
        "max_spec_rel_diff": float(max_diff),
        "consistent": bool(max_diff <= 1e-4),
        "note": (
            "spec reference values recomputed from scipy spherical_jn/spherical_yn; "
            f"max relative difference {max_diff:.2e} (<= 1e-4 -> consistent)"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=float, default=0.1)
    parser.add_argument("--ka", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--subdivisions", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--c", type=float, default=1500.0)
    parser.add_argument("--rho", type=float, default=1025.0)
    parser.add_argument("--U", type=float, default=1.0)
    parser.add_argument("--json", default=str(HERE / "results.json"))
    parser.add_argument("--verdict", default=str(HERE / "verdict.json"))
    args = parser.parse_args()

    a, c, rho, U = args.a, args.c, args.rho, args.U
    grade_sub = max(args.subdivisions)  # tolerance is declared at 1280 panels

    t_start = time.perf_counter()
    runs = []
    for ka in args.ka:
        for sub in args.subdivisions:
            print(f"  ka={ka:<4} sub={sub} ({20 * 4**sub} panels) ...", flush=True)
            runs.append(run_ka(ka, a, c, rho, U, sub))
    wall = time.perf_counter() - t_start

    # ---- grading at the declared mesh (sub = grade_sub) --------------------
    graded = [r for r in runs if r["subdivisions"] == grade_sub]
    worst_l2 = max(r["surface_l2_rel_error"] for r in graded)
    worst_probe = max(r["worst_probe_rel_error"] for r in graded)
    verdict = "PASS" if (worst_l2 <= REL_TOL and worst_probe <= REL_TOL) else "FAIL"

    # ---- mesh convergence (sub=2 vs sub=3) ---------------------------------
    conv = []
    for ka in args.ka:
        r2 = next(r for r in runs if r["ka"] == ka and r["subdivisions"] == 2)
        r3 = next(r for r in runs if r["ka"] == ka and r["subdivisions"] == grade_sub)
        conv.append(
            {
                "ka": ka,
                "l2_sub2_320p": r2["surface_l2_rel_error"],
                "l2_sub3_1280p": r3["surface_l2_rel_error"],
                "probe_sub2": r2["worst_probe_rel_error"],
                "probe_sub3": r3["worst_probe_rel_error"],
            }
        )

    ref_check = reference_check(a, U)

    results = {
        "case": "BEM-ACOUSTIC-TRANSLATING-SPHERE",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "params": {
            "radius_m": a,
            "c_m_s": c,
            "rho_kg_m3": rho,
            "U_m_s": U,
            "ka_values": args.ka,
            "subdivisions": args.subdivisions,
            "grade_subdivisions": grade_sub,
            "probes": "r = 3a,5a,10a x theta = 0,45,90,135,180 deg (azimuth 0)",
            "neumann_data": "q = U * (n_panel . zhat) on each flat panel",
        },
        "reference_check": ref_check,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "surface L2 (1280p) + probes, worst over ka"},
        "runs": runs,
        "worst_surface_l2_at_grade_mesh": worst_l2,
        "worst_probe_rel_error_at_grade_mesh": worst_probe,
        "mesh_convergence": conv,
    }

    out = Path(args.json)
    out.write_text(json.dumps(results, indent=2, default=_json_default) + "\n")

    # ---- verdict.json -------------------------------------------------------
    got_l2 = {str(r["ka"]): r["surface_l2_rel_error"] for r in graded}
    got_probe = {str(r["ka"]): r["worst_probe_rel_error"] for r in graded}
    got_pole = {
        str(r["ka"]): {
            "phi_pole_over_U": abs(complex(r["phi_pole_bem"]["re"], r["phi_pole_bem"]["im"])) / U,
            "p_pole_over_rho_c_U": r["p_pole_over_rho_c_U"],
        }
        for r in graded
    }
    ref_pole = {
        "0.5": {"phi_pole_over_U": 0.05547002, "p_pole_over_rho_c_U": 0.2773501},
        "1.0": {"p_pole_over_rho_c_U": 0.63245553},
        "2.0": {"p_pole_over_rho_c_U": 1.0},
    }
    verdict_payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "surface_l2": "exact phi = A h_1^(1)(kr) cos(theta), A = U/(k h_1'(ka)); L2 over 1280 panel centroids",
            "probes": "exact phi at r=3a,5a,10a x theta=0,45,90,135,180 deg; node rule |phi|<=2% of peak",
            "pole_values": ref_pole,
            "source": "Exact exterior Helmholtz dipole (spherical Hankel l=1), scipy spherical_jn/spherical_yn; spec refs recomputed independently, max diff "
            f"{ref_check['max_spec_rel_diff']:.2e}",
        },
        "got": {
            "surface_l2_rel_error": got_l2,
            "worst_probe_rel_error": got_probe,
            "pole_values": got_pole,
            "method": "tensorbem.acoustic3d.solve_exterior_neumann (CHIEF auto, q=U*(n.zhat)) + field_potential at probes; icosphere sub=3 (1280 panels) for grading",
        },
        "rel_error": {
            "surface_l2": got_l2,
            "worst_surface_l2": worst_l2,
            "probes": got_probe,
            "worst_probe": worst_probe,
        },
        "tolerance": {"rel_tol": REL_TOL},
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/run.py --json benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/results.json",
        "artifacts": [
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/case.json",
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/run.py",
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/results.json",
            "benchmarks/BEM-ACOUSTIC-TRANSLATING-SPHERE/verdict.json",
        ],
        "notes": (
            f"{verdict}: worst surface L2 rel error {worst_l2*100:.3f}% and worst probe rel error "
            f"{worst_probe*100:.3f}% vs {REL_TOL*100:.0f}% tolerance (1280 panels, ka=0.5/1.0/2.0). "
            f"Spec reference values verified independently (max diff {ref_check['max_spec_rel_diff']:.2e}, no correction needed). "
            "Equatorial node graded by predeclared rule |phi| <= 2% of peak amplitude (exact value is 0). "
            f"Mesh convergence sub2->sub3: "
            + ", ".join(f"ka={cv['ka']}: {cv['l2_sub2_320p']*100:.2f}% -> {cv['l2_sub3_1280p']*100:.2f}%" for cv in conv)
            + ". Neumann data q = U*(n_panel.zhat) (exact rigid-body normal velocity on the faceted surface)."
        ),
    }
    Path(args.verdict).write_text(json.dumps(verdict_payload, indent=2, default=_json_default) + "\n")

    print(f"\nverdict: {verdict}  (worst L2 {worst_l2*100:.3f}%, worst probe {worst_probe*100:.3f}%, tol {REL_TOL*100:.0f}%)")
    print(f"wall: {wall:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
