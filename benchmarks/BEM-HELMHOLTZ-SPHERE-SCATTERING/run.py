#!/usr/bin/env python3
"""BEM-HELMHOLTZ-SPHERE-SCATTERING: rigid sphere acoustic scattering benchmark.

One-click reproduction:

    PYTHONPATH=src python3 benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/run.py

Solves the exterior Helmholtz scattering problem (unit plane wave, rigid
sphere a=1 m) with the TensorBEM 3-D Helmholtz BEM (tensorbem.acoustic3d,
CHIEF-augmented exterior Neumann formulation) and compares the total
scattering cross-section sigma against the exact Mie series.

Reference values are recomputed INDEPENDENTLY inside this script (own
partial-wave implementation, not tensorbem.acoustic3d) and cross-checked
against the repo's rigid_sphere_scattering_cross_section.  The spec design
values for ka=1.5/2.0 (0.5892/0.8945) do not reproduce from the cited
formula and were corrected at design-review time (see case.json / notes).

Outputs (written next to this file):
  results.json   full numeric table (zero hand-copy source)
  verdict.json   PASS/FAIL verdict per mission contract
  fig_*.png      comparison / convergence / directivity figures
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn, lpmv

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorbem import acoustic3d as ac
from tensorbem.geometry3d import icosphere

CASE = json.loads((HERE / "case.json").read_text())
RADIUS = float(CASE["params"]["radius_m"])
INCIDENT = np.asarray(CASE["params"]["incident_direction"], dtype=float)
REL_TOL = float(CASE["tolerance"]["rel_tol"])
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


def mie_far_field(ka: float, cos_theta: np.ndarray, n_terms: int = 50) -> np.ndarray:
    """Exact far-field amplitude f(d) = (1/k) sum (2n+1) A_n P_n(cos theta).

    The i^n factors of the partial-wave expansion cancel against the
    (-i)^(n+1) in the Hankel far-field asymptotic, so the far-field
    pattern carries NO i^n.  Verified against the BEM far-field
    (m30680): with i^n the pattern deviates >90%, without it <1.5%.
    """
    A = mie_coefficients(ka, n_terms)
    f = np.zeros_like(cos_theta, dtype=np.complex128)
    for n in range(len(A)):
        f += (2 * n + 1) * A[n] * lpmv(0, n, cos_theta)
    return f / ka


def reference_table() -> dict:
    """Verified reference values + independent cross-checks."""
    refs = {}
    for entry in CASE["ref"]:
        ka = float(entry["quantity"].split("ka=")[1])
        refs[ka] = float(entry["value"])
    # cross-check: independent partial-wave value vs case.json value
    for ka, value in refs.items():
        indep = mie_sigma_over_pi_a2(ka)
        if abs(indep - value) / value > 1e-5:
            raise RuntimeError(f"reference self-check failed at ka={ka}: {indep} vs {value}")
        # cross-check against the repo's own Mie implementation
        repo = ac.rigid_sphere_scattering_cross_section(ka, RADIUS) / (math.pi * RADIUS**2)
        if abs(repo - value) / value > 1e-5:
            raise RuntimeError(f"repo Mie cross-check failed at ka={ka}: {repo} vs {value}")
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
    return mesh, k, sol, sigma, t_solve, t_ff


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


def row_from(ka: float, subdivisions: int, mesh, k, sol, sigma, t_solve, t_ff, refs: dict) -> dict:
    sigma_norm = sigma / (math.pi * RADIUS**2)
    ref = refs[ka]
    rel_err = abs(sigma_norm - ref) / ref
    return {
        "ka": ka,
        "subdivisions": subdivisions,
        "panel_count": int(mesh.panel_count),
        "frequency_hz": k * 1500.0 / (2.0 * math.pi),
        "sigma_m2": sigma,
        "sigma_over_pi_a2": sigma_norm,
        "ref_sigma_over_pi_a2": ref,
        "rel_error": rel_err,
        "pass": rel_err <= REL_TOL,
        "solve_time_s": round(t_solve, 2),
        "far_field_time_s": round(t_ff, 2),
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
    ka_grid = np.linspace(0.2, 2.2, 101)
    mie_curve = np.array([mie_sigma_over_pi_a2(float(x)) for x in ka_grid])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(ka_grid, mie_curve, "k-", lw=1.5, label="Mie series (exact)")
    for i, r in enumerate(rows):
        ax.plot(r["ka"], r["sigma_over_pi_a2"], "o", ms=9,
                color="tab:blue" if r["pass"] else "tab:red",
                label=f"BEM ({r['panel_count']} panels)" if i == 0 else None)
    ax.fill_between(ka_grid, mie_curve * (1 - REL_TOL), mie_curve * (1 + REL_TOL),
                    color="green", alpha=0.15, label=f"±{REL_TOL*100:.0f}% tolerance")
    ax.set_xlabel("ka")
    ax.set_ylabel(r"scattering cross-section $\sigma/(\pi a^2)$")
    ax.set_title("Rigid sphere scattering: BEM vs Mie series")
    ax.legend()
    ax.grid(alpha=0.3)
    p = HERE / "fig_sigma_vs_ka.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p.name))

    # 2) mesh convergence
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for ka in sorted({r["ka"] for r in conv_rows}):
        sub = sorted([r for r in conv_rows if r["ka"] == ka], key=lambda r: r["panel_count"])
        ax.semilogy([r["panel_count"] for r in sub],
                    [max(r["rel_error"], 1e-6) for r in sub], "o-", label=f"ka={ka}")
    ax.axhline(REL_TOL, color="red", ls="--", label=f"tolerance {REL_TOL*100:.0f}%")
    ax.set_xlabel("panel count")
    ax.set_ylabel("relative error of sigma/(pi a^2)")
    ax.set_title("Mesh convergence")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    p = HERE / "fig_convergence.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p.name))

    # 3) far-field directivity BEM vs Mie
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
    refs = reference_table()
    print(f"reference self-check OK: {refs}")

    rows, conv_rows, solutions = [], [], {}
    for spec in CASE["study"]["main"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        mesh, k, sol, sigma, t_solve, t_ff = solve_case(ka, sub)
        r = row_from(ka, sub, mesh, k, sol, sigma, t_solve, t_ff, refs)
        rows.append(r)
        solutions[(ka, sub)] = (mesh, k, sol)
        print(f"MAIN  ka={r['ka']:.1f} panels={r['panel_count']:5d} "
              f"sigma/pi={r['sigma_over_pi_a2']:.6f} ref={r['ref_sigma_over_pi_a2']:.6f} "
              f"err={r['rel_error']*100:.3f}% [{'PASS' if r['pass'] else 'FAIL'}] "
              f"({r['solve_time_s']:.1f}s)", flush=True)
    for spec in CASE["study"]["convergence"]:
        ka, sub = spec["ka"], spec["subdivisions"]
        if (ka, sub) in solutions:
            mesh, k, sol = solutions[(ka, sub)]
            sigma = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity)
            r = row_from(ka, sub, mesh, k, sol, sigma, 0.0, 0.0, refs)
        else:
            mesh, k, sol, sigma, t_solve, t_ff = solve_case(ka, sub)
            r = row_from(ka, sub, mesh, k, sol, sigma, t_solve, t_ff, refs)
            solutions[(ka, sub)] = (mesh, k, sol)
        conv_rows.append(r)
        print(f"CONV  ka={r['ka']:.1f} panels={r['panel_count']:5d} "
              f"err={r['rel_error']*100:.3f}%", flush=True)

    dirs = []
    for ka, sub in ((1.0, 3), (2.0, 4)):
        mesh, k, sol = solutions[(ka, sub)]
        d = directivity(ka, mesh, k, sol)
        dirs.append(d)
        print(f"DIR   ka={d['ka']:.1f} max |f| rel dev vs Mie: {d['max_rel_dev']*100:.2f}%",
              flush=True)

    # quadrature sensitivity on the ka=2.0 main solution
    mesh, k, sol = solutions[(2.0, 4)]
    sig_128 = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity, 128, 128)
    sig_64 = far_field_sigma(mesh, k, sol.phi, sol.normal_velocity, 64, 64)
    quad_sens = abs(sig_128 - sig_64) / sig_128
    print(f"QUAD  ka=2.0 sigma 64x64 vs 128x128 rel diff: {quad_sens*100:.4f}%")

    worst = max(r["rel_error"] for r in rows)
    verdict = "PASS" if all(r["pass"] for r in rows) else "FAIL"

    results = {
        "case": CASE["code"],
        "mission_id": CASE["mission_id"],
        "round": CASE["round"],
        "solver": "tensorbem.acoustic3d (exterior Helmholtz BEM, CHIEF n=5)",
        "params": CASE["params"],
        "reference": "Mie series, independently recomputed (see case.json ref entries)",
        "rows": rows,
        "convergence_rows": conv_rows,
        "directivity": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            for d in dirs
        ],
        "quadrature_sensitivity": {
            "ka": 2.0,
            "sigma_128x128": sig_128,
            "sigma_64x64": sig_64,
            "rel_diff": quad_sens,
        },
        "worst_rel_error": worst,
        "verdict": verdict,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    verdict_doc = {
        "mission_id": CASE["mission_id"],
        "round": CASE["round"],
        "verdict": verdict,
        "ref": {f"ka={r['ka']}": r["ref_sigma_over_pi_a2"] for r in rows},
        "got": {f"ka={r['ka']}": r["sigma_over_pi_a2"] for r in rows},
        "rel_error": {f"ka={r['ka']}": r["rel_error"] for r in rows},
        "tolerance": CASE["tolerance"],
        "repro_cmd": CASE["repro_cmd"],
        "artifacts": [
            "benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/results.json",
            "benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/fig_sigma_vs_ka.png",
            "benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/fig_convergence.png",
            "benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING/fig_directivity.png",
        ],
        "notes": (
            "R2 (mission 30639): R1 FAIL root cause was the loong64 cluster LAPACK "
            "gelsd/SVD defect in the production lstsq solve path (boundary residual "
            "~0.5 instead of ~1e-6; cj8502). Fixed in tensorbem.acoustic3d: the "
            "CHIEF-augmented least-squares solve now carries a normal-equation "
            "residual guard (LEAST_SQUARES_RESIDUAL_GUARD=1e-6; a true LS minimiser "
            "satisfies A^H(Ax-b)=0 to round-off regardless of discretisation error) "
            "with a normal-equations/gesv fallback (bit-identical x86/loong64, "
            "cj8505) and fails loudly if both paths fail; "
            "HelmholtzSolution.solve_path records the path used. Also made "
            "sphere_directions use the backend-independent kernels3d.leggauss "
            "wrapper (raw numpy leggauss raises LinAlgError on loong64). "
            "Regression tests: tests/test_acoustic3d.py::test_lstsq_residual_guard_* "
            "(fail pre-fix, pass post-fix, valid on both architectures). "
            "Reference values unchanged from R1 (independently recomputed, "
            "partial-wave sum N=50 + direct far-field integration, 5-digit "
            "agreement; spec design values corrected: ka=0.5 0.038637->0.03874356; "
            "ka=1.0 0.3221->0.32162886; ka=1.5 0.5892->0.60494101; "
            "ka=2.0 0.8945->0.78150004). "
            "Worst rel_error over the 4 main ka values: "
            f"{worst*100:.3f}% vs tolerance {REL_TOL*100:.0f}%."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")

    figs = make_figures(rows, conv_rows, dirs)
    print(f"\nverdict: {verdict} (worst rel_error {worst*100:.3f}%)")
    print(f"figures: {figs}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
