#!/usr/bin/env python3
"""BEM-ACOUSTIC-SPHERE-SCATTERING: rigid-sphere acoustic scattering vs exact Mie series.

One-click reproduction (from the repo root):

    PYTHONPATH=src python3 benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/run.py

Method
------
* BEM side: TensorBEM Helmholtz exterior Neumann solve
  (``tensorbem.acoustic3d.solve_rigid_scattering``) on an icosphere mesh,
  scattered potential evaluated at the observation points with
  ``field_potential``; total scattering cross-section from
  ``scattering_cross_section`` (far-field pattern integral).
* Reference side: exact Mie series for a rigid sphere,
  ``phi_s = sum_n (2n+1) i^n A_n h_n^(1)(kr) P_n(cos theta)``,
  ``A_n = -j_n'(ka)/h_n^(1)'(ka)`` (Tranter 1953 p.243; Morse & Ingard 1968
  sec 8.4), truncated at n = 19 (20 terms).  The reference is evaluated
  independently with scipy.special spherical_jn/spherical_yn
  (h_n = j_n + i y_n) and cross-checked against the repo's
  ``tensorbem.acoustic3d.rigid_sphere_mie_coefficients`` (the only
  non-trivial part of the reference; h_n(kr) is scipy on both sides).
  NOTE: the spec's locator function ``rigid_sphere_scattered_potential`` is
  broken for every input shape (scalar-only ``_sphere_hankel``; axis-1 norm
  on 1-D input) and has no test coverage -> recorded as ecosystem friction.
* Normalisation: the BEM solve uses a unit-amplitude incident potential
  (``incident_plane_wave`` amplitude 1), so the incident particle-velocity
  amplitude is U_0 = k.  With p = i*omega*rho*phi and omega = c*k,
  |p_scat|/(rho*c*U_0) = |phi_scat| exactly; both sides are compared in
  that normalisation.
* sigma_scat reference: exact Mie value (4*pi/k^2) * sum_n (2n+1)|A_n|^2
  (n = 0..19), cross-checked against
  ``rigid_sphere_scattering_cross_section``.  The low-ka asymptote
  (4*pi*a^2/3)(ka)^4 is reported only as a sanity check (it is an
  O((ka)^2)-accurate approximation, not the reference, at ka = 0.667).

Outputs (written next to this file): results.json, verdict.json,
scattering_comparison.png.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval
from scipy.special import spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem import icosphere  # noqa: E402
from tensorbem.acoustic3d import (  # noqa: E402
    field_potential,
    rigid_sphere_mie_coefficients,
    rigid_sphere_scattering_cross_section,
    scattering_cross_section,
    solve_rigid_scattering,
)


def sph_hankel_1(n: int, x: np.ndarray | float) -> np.ndarray | complex:
    """h_n^(1)(x) = j_n(x) + i y_n(x) (scipy 1.15+ removed spherical_hankel_1)."""
    return spherical_jn(n, x) + 1j * spherical_yn(n, x)


def mie_coefficients(k: float, a: float, n_terms: int) -> np.ndarray:
    """A_n = -j_n'(ka)/h_n^(1)'(ka) via scipy (independent of repo code)."""
    ka = k * a
    out = np.empty(n_terms, dtype=np.complex128)
    for n in range(n_terms):
        jn_d = spherical_jn(n, ka, derivative=True)
        hn_d = spherical_jn(n, ka, derivative=True) + 1j * spherical_yn(n, ka, derivative=True)
        out[n] = -jn_d / hn_d
    return out


def mie_potential_independent(k: float, a: float, d: np.ndarray, points: np.ndarray,
                              n_terms: int) -> np.ndarray:
    """Exact scattered potential of a rigid sphere in a unit plane wave (Mie series)."""
    x = np.asarray(points, dtype=float)
    r = np.linalg.norm(x, axis=1)
    cos_theta = np.clip((x @ d) / np.maximum(r, np.finfo(float).tiny), -1.0, 1.0)
    coeffs = mie_coefficients(k, a, n_terms)
    total = np.zeros(x.shape[0], dtype=np.complex128)
    for n, coeff in enumerate(coeffs):
        if abs(coeff) <= 1e-14:
            continue
        total += (2 * n + 1) * (1j ** n) * coeff * sph_hankel_1(n, k * r) * legval(
            cos_theta, [0.0] * n + [1.0]
        )
    return total


def main() -> int:
    t0 = time.time()
    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    a = float(p["radius_m"])
    c = float(p["c_m_s"])
    rho = float(p["rho_kg_m3"])
    omega = float(p["omega_rad_s"])
    k = omega / c
    n_terms = int(p["n_mie_terms"])
    d = np.asarray(p["incident_direction"], dtype=float)
    d = d / np.linalg.norm(d)
    rel_tol = float(case["tolerance"]["rel_tol"])

    # --- mesh -------------------------------------------------------------
    # spec asks for 640 panels; icosphere counts are 20*4^s, so use the
    # closest count >= 640 (subdivisions=3 -> 1280 panels).
    mesh = icosphere(3, a)
    n_panels = int(mesh.panel_count)

    # --- observation points ------------------------------------------------
    obs: list[tuple[float, float, np.ndarray]] = []
    for r in p["observation_radii_m"]:
        for th_deg in p["observation_angles_deg"]:
            th = math.radians(th_deg)
            obs.append((float(r), th_deg, np.array([r * math.sin(th), 0.0, r * math.cos(th)])))
    obs_pts = np.array([o[2] for o in obs])

    # --- BEM solve ----------------------------------------------------------
    sol = solve_rigid_scattering(mesh, k, d)
    phi_obs = field_potential(mesh, k, sol.phi, sol.normal_velocity, obs_pts)
    # unit incident potential amplitude -> U_0 = k, |p|/(rho c U_0) = |phi_s|
    bem_norm = np.abs(phi_obs)
    sigma_bem = scattering_cross_section(mesh, k, sol.phi, sol.normal_velocity,
                                         n_theta=64, n_phi=64)

    # --- reference: independent Mie (scipy) ---------------------------------
    mie_obs = mie_potential_independent(k, a, d, obs_pts, n_terms)
    ref_norm = np.abs(mie_obs)
    # cross-check the repo's Mie coefficients (spec locator
    # rigid_sphere_scattered_potential is broken for all input shapes)
    # repo convention: n_terms arg is the max order n (returns n+1 coeffs)
    repo_coeffs = rigid_sphere_mie_coefficients(k, a, n_terms - 1)
    mie_crosscheck_max = float(np.max(np.abs(mie_coefficients(k, a, n_terms) - repo_coeffs)))
    sigma_mie = float(4.0 * math.pi / k**2 * np.sum(
        (2.0 * np.arange(n_terms) + 1.0) * np.abs(mie_coefficients(k, a, n_terms)) ** 2))
    sigma_mie_repo = rigid_sphere_scattering_cross_section(k, a, n_terms=n_terms)
    sigma_lowka = (4.0 * math.pi * a**2 / 3.0) * (k * a) ** 4

    # --- comparison ----------------------------------------------------------
    labels = [f"r={r:g}_theta={th:g}deg" for r, th, _ in obs]
    rel_err = {lab: float(abs(g - f) / f) for lab, g, f in zip(labels, bem_norm, ref_norm)}
    worst = max(rel_err, key=rel_err.get)
    sigma_rel_err = abs(sigma_bem - sigma_mie) / sigma_mie

    pressure_pass = max(rel_err.values()) <= rel_tol
    sigma_pass = sigma_rel_err <= rel_tol
    verdict = "PASS" if (pressure_pass and sigma_pass) else "FAIL"

    results = {
        "case": case["code"],
        "mission_id": 31571,
        "round": 1,
        "params": {
            **p,
            "k_rad_per_m": k,
            "ka": k * a,
            "mesh_panels": n_panels,
            "mesh_note": "spec 640 panels not a valid icosphere count (20*4^s); used 1280",
        },
        "normalisation": "|p_scat|/(rho*c*U_0) with unit incident potential amplitude (U_0 = k)",
        "ref": {
            "pressure_normalised": {lab: float(v) for lab, v in zip(labels, ref_norm)},
            "sigma_scat_m2": sigma_mie,
            "sigma_scat_lowka_asymptote_m2": sigma_lowka,
            "mie_crosscheck_max_abs_diff": mie_crosscheck_max,
            "sigma_mie_repo_value": sigma_mie_repo,
        },
        "got": {
            "pressure_normalised": {lab: float(v) for lab, v in zip(labels, bem_norm)},
            "sigma_scat_m2": float(sigma_bem),
        },
        "rel_error": {
            "pressure_normalised": rel_err,
            "pressure_worst_case": float(rel_err[worst]),
            "worst_case_label": worst,
            "sigma_scat": float(sigma_rel_err),
        },
        "tolerance": case["tolerance"],
        "verdict": verdict,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # --- figure --------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
        for r in p["observation_radii_m"]:
            sel = [i for i, (rr, _, _) in enumerate(obs) if rr == r]
            th = [obs[i][1] for i in sel]
            ax1.plot(th, [ref_norm[i] for i in sel], "-", label=f"Mie r={r:g}")
            ax1.plot(th, [bem_norm[i] for i in sel], "o", ms=4, label=f"BEM r={r:g}")
        ax1.set_xlabel("theta from incidence (deg)")
        ax1.set_ylabel("|p_scat| / (rho c U_0)")
        ax1.set_title("Rigid sphere scattering, ka=%.3f" % (k * a))
        ax1.legend(fontsize=7, ncol=2)
        ax1.grid(alpha=0.3)

        bars = ax2.bar(["sigma Mie (ref)", "sigma BEM"], [sigma_mie, sigma_bem],
                       color=["tab:blue", "tab:red"])
        ax2.set_ylabel("sigma_scat (m$^2$)")
        ax2.set_title(f"rel err = {sigma_rel_err:.2%}")
        for b, v in zip(bars, [sigma_mie, sigma_bem]):
            ax2.annotate(f"{v:.3e}", (b.get_x() + b.get_width() / 2, v),
                         ha="center", va="bottom", fontsize=8)
        ax2.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(HERE / "scattering_comparison.png", dpi=140)
        plt.close(fig)
    except Exception as exc:  # figure is not verdict-critical
        print(f"figure skipped: {exc}", file=sys.stderr)

    # --- verdict --------------------------------------------------------------
    verdict_doc = {
        "mission_id": 31571,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "pressure_normalised": results["ref"]["pressure_normalised"],
            "sigma_scat_m2": sigma_mie,
        },
        "got": {
            "pressure_normalised": results["got"]["pressure_normalised"],
            "sigma_scat_m2": float(sigma_bem),
        },
        "rel_error": {
            "pressure_worst_case": results["rel_error"]["pressure_worst_case"],
            "pressure_worst_case_label": worst,
            "sigma_scat": float(sigma_rel_err),
        },
        "tolerance": case["tolerance"],
        "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/run.py",
        "artifacts": [
            "benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/case.json",
            "benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/run.py",
            "benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/results.json",
            "benchmarks/BEM-ACOUSTIC-SPHERE-SCATTERING/scattering_comparison.png",
        ],
        "notes": (
            "Reference = exact Mie series (Tranter 1953 p.243; Morse & Ingard 1968 sec 8.4), "
            "20 terms, evaluated independently with scipy.special (spherical_jn/spherical_yn) and "
            "cross-checked against tensorbem.acoustic3d.rigid_sphere_mie_coefficients "
            f"(max abs diff {mie_crosscheck_max:.2e}). "
            "Spec ref values were 0.0 placeholders ('evaluated at run time'); realised reference: "
            f"|p_scat|/(rho c U_0) at r=0.2, theta=0 is {ref_norm[0]:.6e}; sigma_scat exact Mie = "
            f"{sigma_mie:.6e} m^2 (low-ka asymptote (4 pi a^2/3)(ka)^4 = {sigma_lowka:.6e} m^2, "
            "ratio 0.583 -> asymptote NOT used as reference at ka=0.667). "
            "Mesh: spec 'icosphere 640 panels' is not a valid icosphere count (20*4^s); used "
            "subdivisions=3 -> 1280 panels. "
            "Spec suggested_command references tensorbem.benchmarks.acoustic3d_pulse_case which does "
            "not exist in the repo; run.py above is the one-click reproduction. "
            "Friction: spec locator rigid_sphere_scattered_potential is broken for all input shapes "
            "(scalar-only _sphere_hankel) and has no test coverage. "
            "Verdict rule: PASS iff worst-case pressure rel_error <= 0.05 AND sigma rel_error <= 0.05."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({
        "verdict": verdict,
        "worst_pressure_rel_err": results["rel_error"]["pressure_worst_case"],
        "worst_label": worst,
        "sigma_rel_err": float(sigma_rel_err),
        "wall_time_s": results["wall_time_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
