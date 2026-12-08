#!/usr/bin/env python3
"""TENSORBEM-HELMHOLTZ-SPHERE-MIE: rigid sphere acoustic scattering vs Mie series.

One-click reproduction:

    PYTHONPATH=src python3 papers/artifacts/tensorbem-helmholtz-sphere-mie/run.py

Solves the exterior Helmholtz scattering problem (unit plane wave, rigid
sphere a=1 m) with the TensorBEM 3-D Helmholtz BEM (tensorbem.acoustic3d,
CHIEF-augmented exterior Neumann formulation) and compares
  * the total scattering cross-section sigma/(pi*a^2), and
  * the backscattering intensity |f(pi)|^2 (far-field amplitude in the
    direction opposite to the incident wave),
against the exact Mie series at ka = 0.5 / 1 / 2 / 4 / 8.

Reference values are recomputed INDEPENDENTLY inside this script (own
partial-wave Mie implementation, not tensorbem.acoustic3d) and cross-checked
against the repo's rigid_sphere_scattering_cross_section.  This extends the
ka=0.5-2.0 verification (BEM-HELMHOLTZ-SPHERE-SCATTERING, m30639/m30680) to
ka=4 and ka=8 and adds the backscattering channel.

Outputs (written next to this file):
  results.json   full numeric table (zero hand-copy source) + sha256
  verdict.json   PASS/FAIL verdict per mission contract
  fig_*.png      comparison / convergence / directivity figures
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn, lpmv

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

CASE = json.loads((HERE / "case.json").read_text())
RADIUS = float(CASE["params"]["radius_m"])
INCIDENT = np.asarray(CASE["params"]["incident_direction"], dtype=float)
BACKSCATTER = np.asarray(CASE["params"]["backscatter_direction"], dtype=float)
SIGMA_TOL = float(CASE["tolerance"]["sigma_rel_tol"])
BACK_TOL = float(CASE["tolerance"]["backscatter_rel_tol"])
N_THETA, N_PHI = 128, 128  # far-field solid-angle quadrature (see far_field_sigma)


# ---------------------------------------------------------------------------
# Independent Mie-series reference (own implementation, not tensorbem)
# ---------------------------------------------------------------------------


def mie_coefficients(ka: float, n_terms: int) -> np.ndarray:
    """A_n = -j_n'(ka)/h_n^(1)'(ka) for n = 0..n_terms."""
    out = np.empty(n_terms + 1, dtype=np.complex128)
    for n in range(n_terms + 1):
        dj = float(spherical_jn(n, ka, derivative=True))
        dy = float(spherical_yn(n, ka, derivative=True))
        out[n] = -dj / (dj + 1j * dy)
    return out


def mie_sigma_over_pi_a2(ka: float, n_terms: int = 50) -> float:
    """sigma/(pi*a^2) = (4/ka^2) * sum_n (2n+1)|A_n|^2 (a=1)."""
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    return float(4.0 / ka**2 * np.sum((2.0 * orders + 1.0) * np.abs(A) ** 2))


def mie_backscatter_intensity(ka: float, n_terms: int = 50) -> float:
    """|f(pi)|^2 = |(1/k) sum_n (2n+1) A_n P_n(-1)|^2 = |(1/k) sum_n (2n+1) A_n (-1)^n|^2.

    The far-field pattern of the partial-wave expansion is
    f(theta) = (1/k) sum_n (2n+1) A_n P_n(cos theta) (the i^n factors of the
    expansion cancel the (-i)^(n+1) of the Hankel far-field asymptotic, so
    the pattern carries NO i^n -- verified against the BEM far-field in
    BEM-HELMHOLTZ-SPHERE-SCATTERING m30680).  At theta=pi, P_n(-1)=(-1)^n.
    """
    A = mie_coefficients(ka, n_terms)
    orders = np.arange(len(A))
    f = (1.0 / ka) * np.sum((2.0 * orders + 1.0) * A * (-1.0) ** orders)
    return float(np.abs(f) ** 2)


def mie_far_field(ka: float, cos_theta: np.ndarray, n_terms: int = 50) -> np.ndarray:
    """Exact far-field amplitude f(d) = (1/k) sum (2n+1) A_n P_n(cos theta)."""
    A = mie_coefficients(ka, n_terms)
    f = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(len(A)):
        f += (2 * n + 1) * A[n] * lpmv(0, n, cos_theta)
    return f / ka


def reference_table() -> dict:
    """Verified reference values + independent cross-checks."""
    refs = {}
    for entry in CASE["ref"]:
        q = entry["quantity"]
        if "sigma" in q:
            ka = float(q.split("ka=")[1].split(")")[0])
            refs.setdefault("sigma", {})[ka] = float(entry["value"])
        elif "backscattering" in q:
            ka = float(q.split("ka=")[1].split(")")[0])
            refs.setdefault("back", {})[ka] = float(entry["value"])
    # cross-check: independent partial-wave value vs case.json value
    for ka, value in refs["sigma"].items():
        indep = mie_sigma_over_pi_a2(ka)
        if abs(indep - value) / value > 1e-5:
            raise RuntimeError(f"sigma reference self-check failed at ka={ka}: {indep} vs {value}")
        # cross-check against the repo's own Mie implementation
        repo = ac.rigid_sphere_scattering_cross_section(ka, RADIUS) / (math.pi * RADIUS**2)
        if abs(repo - value) / value > 1e-5:
            raise RuntimeError(f"repo Mie cross-check failed at ka={ka}: {repo} vs {value}")
    for ka, value in refs["back"].items():
        indep = mie_backscatter_intensity(ka)
        if abs(indep - value) / value > 1e-5:
            raise RuntimeError(f"backscatter reference self-check failed at ka={ka}: {indep} vs {value}")
    return refs


# ---------------------------------------------------------------------------
# BEM study
# ---------------------------------------------------------------------------


def solve_case(ka: float, subdivisions: int):
    """Mesh + solve + far-field cross-section for one (ka, mesh) pair."""
    mesh = icosphere(subdivisions, RADIUS)
    k = ka / RADIUS
    t0 = time.time()
    sol = ac.solve_rigid_scattering(mesh, k, INCIDENT)
    t_solve = time.time() - t0
    t0 = time.time()
    sigma = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity)
    t_ff = time.time() - t0
    t0 = time.time()
    f_back = ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, BACKSCATTER[None, :])
    back = float(np.abs(f_back[0]) ** 2)
    t_back = time.time() - t0
    return mesh, k, sol, sigma, back, t_solve, t_ff, t_back


def far_field_sigma(mesh, k, phi, q, n_theta: int = N_THETA, n_phi: int = N_PHI) -> float:
    """sigma = int |f(d)|^2 dOmega.

    Midpoint rule in mu=cos(theta) (no poles, no eigensolver) + periodic
    trapezoid in azimuth.  Deliberately NOT numpy leggauss: leggauss(64)
    raises LinAlgError (eigenvalues did not converge) on the loong64 cluster
    node's BLAS, which would make the benchmark non-reproducible there.
    """
    mu = -1.0 + (np.arange(n_theta) + 0.5) * (2.0 / n_theta)
    az = 2.0 * math.pi * np.arange(n_phi) / n_phi
    MU, AZ = np.meshgrid(mu, az, indexing="ij")
    S = np.sqrt(np.clip(1.0 - MU**2, 0.0, None))
    dirs = np.stack([S * np.cos(AZ), S * np.sin(AZ), MU], axis=2).reshape(-1, 3)
    f = ac.far_field_amplitude(mesh, k, phi, q, dirs)
    f2 = np.abs(f.reshape(n_theta, n_phi)) ** 2
    return float((2.0 / n_theta) * (2.0 * math.pi / n_phi) * f2.sum())


def row_from(ka: float, subdivisions: int, mesh, k, sol, sigma, back, t_solve, t_ff, t_back, refs: dict) -> dict:
    sigma_norm = sigma / (math.pi * RADIUS**2)
    ref_sigma = refs["sigma"][ka]
    ref_back = refs["back"][ka]
    rel_err_sigma = abs(sigma_norm - ref_sigma) / ref_sigma
    rel_err_back = abs(back - ref_back) / ref_back
    return {
        "ka": ka,
        "subdivisions": subdivisions,
        "panel_count": int(mesh.panel_count),
        "frequency_hz": k * 1500.0 / (2.0 * math.pi),
        "sigma_m2": sigma,
        "sigma_over_pi_a2": sigma_norm,
        "ref_sigma_over_pi_a2": ref_sigma,
        "sigma_rel_error": rel_err_sigma,
        "sigma_pass": rel_err_sigma <= SIGMA_TOL,
        "backscatter_intensity": back,
        "ref_backscatter_intensity": ref_back,
        "backscatter_rel_error": rel_err_back,
        "backscatter_pass": rel_err_back <= BACK_TOL,
        "solve_time_s": round(t_solve, 2),
        "far_field_time_s": round(t_ff, 2),
        "backscatter_time_s": round(t_back, 2),
        "boundary_relative_residual": sol.boundary_relative_residual,
        "chief_relative_residual": sol.chief_relative_residual,
        "panels_per_wavelength": sol.panels_per_wavelength,
    }


def directivity(ka: float, mesh, k, sol, n_theta_cut: int = 181) -> dict:
    """BEM vs exact Mie far-field pattern in the plane of incidence."""
    theta = np.linspace(0.0, math.pi, n_theta_cut)
    # plane of incidence: x-z plane, theta measured from +x (incident dir)
    dirs = np.stack([np.cos(theta), np.zeros_like(theta), np.sin(theta)], axis=1)
    f_bem = np.abs(ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, dirs))
    f_mie = np.abs(mie_far_field(ka, np.cos(theta)))
    return {
        "ka": ka,
        "panel_count": int(mesh.panel_count),
        "theta_deg": np.degrees(theta),
        "ff_bem": f_bem,
        "ff_mie": f_mie,
        "max_rel_dev": float(np.max(np.abs(f_bem - f_mie) / f_mie)),
    }


def make_figures(rows: list, conv_rows: list, dirs: list) -> list:
    figs = []

    # 1) sigma vs ka: Mie curve + BEM points + tolerance band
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

    # 2) backscattering intensity vs ka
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

    # 3) mesh convergence (sigma)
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

    # 4) far-field directivity BEM vs Mie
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


def write_results(rows: list, conv_rows: list, dirs: list, figs: list, refs: dict) -> None:
    """Write results.json (with self-hash) and verdict.json."""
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
        "figures": figs,
        "tolerance": {
            "sigma_rel_tol": SIGMA_TOL,
            "backscatter_rel_tol": BACK_TOL,
        },
    }
    # self-hash: blank the sha256 field, hash the canonical blob, restore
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


def main() -> int:
    refs = reference_table()
    print(f"reference self-check OK: sigma={refs['sigma']} back={refs['back']}", flush=True)

    rows, conv_rows, solutions = [], [], {}
    for spec in CASE["study"]["main"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        mesh, k, sol, sigma, back, t_solve, t_ff, t_back = solve_case(ka, sub)
        r = row_from(ka, sub, mesh, k, sol, sigma, back, t_solve, t_ff, t_back, refs)
        rows.append(r)
        solutions[(ka, sub)] = (mesh, k, sol)
        print(f"MAIN  ka={r['ka']:.1f} panels={r['panel_count']:5d} "
              f"sigma/pi={r['sigma_over_pi_a2']:.6f} ref={r['ref_sigma_over_pi_a2']:.6f} "
              f"err={r['sigma_rel_error']*100:.3f}% "
              f"back={r['backscatter_intensity']:.6e} ref={r['ref_backscatter_intensity']:.6e} "
              f"err={r['backscatter_rel_error']*100:.3f}% "
              f"[{'PASS' if r['sigma_pass'] and r['backscatter_pass'] else 'FAIL'}] "
              f"({r['solve_time_s']:.1f}s)", flush=True)
    for spec in CASE["study"]["convergence"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        if (ka, sub) in solutions:
            mesh, k, sol = solutions[(ka, sub)]
            sigma = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity)
            f_back = ac.far_field_amplitude(mesh, k, sol.phi, sol.normal_velocity, BACKSCATTER[None, :])
            back = float(np.abs(f_back[0]) ** 2)
            r = row_from(ka, sub, mesh, k, sol, sigma, back, 0.0, 0.0, 0.0, refs)
        else:
            mesh, k, sol, sigma, back, t_solve, t_ff, t_back = solve_case(ka, sub)
            r = row_from(ka, sub, mesh, k, sol, sigma, back, t_solve, t_ff, t_back, refs)
            solutions[(ka, sub)] = (mesh, k, sol)
        conv_rows.append(r)
        print(f"CONV  ka={r['ka']:.1f} panels={r['panel_count']:5d} "
              f"sigma_err={r['sigma_rel_error']*100:.3f}% back_err={r['backscatter_rel_error']*100:.3f}%",
              flush=True)

    dirs = []
    for ka, sub in ((1.0, 3), (2.0, 4), (4.0, 5), (8.0, 5)):
        if (ka, sub) not in solutions:
            continue
        mesh, k, sol = solutions[(ka, sub)]
        d = directivity(ka, mesh, k, sol)
        dirs.append(d)
        print(f"DIR   ka={d['ka']:.1f} max |f| rel dev vs Mie: {d['max_rel_dev']*100:.2f}%",
              flush=True)

    # quadrature sensitivity on the ka=8.0 main solution
    if (8.0, 5) in solutions:
        mesh, k, sol = solutions[(8.0, 5)]
        sig_128 = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity, 128, 128)
        sig_64 = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity, 64, 64)
        quad_sens = abs(sig_128 - sig_64) / sig_128
        print(f"QUAD  ka=8.0 sigma 64x64 vs 128x128 rel diff: {quad_sens*100:.4f}%")

    figs = make_figures(rows, conv_rows, dirs)
    write_results(rows, conv_rows, dirs, figs, refs)

    worst_sigma = max(r["sigma_rel_error"] for r in rows)
    worst_back = max(r["backscatter_rel_error"] for r in rows)
    print(f"\nworst sigma rel error: {worst_sigma*100:.3f}% (tol {SIGMA_TOL*100:.0f}%)")
    print(f"worst backscatter rel error: {worst_back*100:.3f}% (tol {BACK_TOL*100:.0f}%)")
    ok = all(r["sigma_pass"] and r["backscatter_pass"] for r in rows)
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
