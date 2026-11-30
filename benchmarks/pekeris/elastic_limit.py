#!/usr/bin/env python
"""W56: elastic ice-cover limit degradation of the Pekeris two-layer waveguide.

The elastic (Kirchhoff-Love) ice-plate top boundary of the Pekeris two-layer
waveguide has the Robin coefficient

    m = rho_w omega^2 / (rho_i h omega^2 - D k_r^4),   D = E h^3 / (12 (1 - nu^2)).

As the plate thickness h -> 0 (with E fixed) the mass term rho_i h omega^2
dominates the bending term D k_r^4 ~ h^3, so m -> +inf and the plate dispersion
``W = kz vp0 - m v0_kz`` degenerates to the pressure-release branch equation
``-v0_kz = 0`` (``tan(kz H) = -kz/Y``).  Every trapped-mode wavenumber k_r,m must
therefore converge monotonically to the pressure-release value.

This driver traces that degradation path and machine-judges three criteria:

  C1  limit relative error < 1e-6: at the thinnest plate of the path,
      max_m |k_r,ice - k_r,pr| / k_pr < 1e-6;
  C2  all 5 trapped modes reported at every degradation step (n_modes == 5);
  C3  degradation path monotonic: the max relative deviation is non-increasing
      as h decreases (each step <= previous step).

Written artifacts (every number is computed at run time, nothing typed by hand):

    benchmarks/pekeris/elastic_limit.json
    benchmarks/pekeris/fig_elastic_limit.png
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import tensorbem.pekeris_acoustics as PA  # noqa: E402

OUT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------
# case definition (declared inputs, not transcribed results)
# ----------------------------------------------------------------------------------

CASE = PA.PekerisCase(
    depth_m=100.0,
    c_water_m_s=1500.0,
    c_bottom_m_s=1600.0,
    rho_water_kg_m3=1000.0,
    rho_bottom_kg_m3=1800.0,
)
F_HZ = 100.0          # 5 trapped modes at this frequency (kz_max H / pi = 4.64)
R_M = 1000.0          # receiver range for the TL comparison
Z_RECEIVER = 50.0     # receiver depth
Z_SOURCE = 50.0       # source depth
E_PA = 7.0e9          # physical ice Young modulus [Pa]
RHO_ICE = 910.0       # ice density [kg/m^3]
NU = 0.3              # ice Poisson ratio
H_MIN = 1.0e-6        # thinnest plate of the degradation path [m]
H_MAX = 1.5           # thickest (physical) plate [m]
N_STEPS = 24          # geometric degradation steps

LIMIT_REL_ERR = 1.0e-6   # C1 threshold
N_MODES_EXPECTED = 5     # C2 expected trapped-mode count at F_HZ
MONO_TOL = 1.0e-12       # C3 tolerance on the non-increasing check


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:  # pragma: no cover - environment dependent
        return "unknown"


def sha256_of(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=float).encode()
    ).hexdigest()


def module_sha256() -> str:
    return hashlib.sha256(
        Path(REPO / "src" / "tensorbem" / "pekeris_acoustics.py").read_bytes()
    ).hexdigest()


def driver_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def max_rel_dev_kr(roots_ice: list[float], roots_pr: list[float]) -> float:
    """max_m |k_r,ice - k_r,pr| / k_r,pr over the common mode set."""
    return float(
        max(
            (abs(a - b) / b for a, b in zip(roots_ice, roots_pr)),
            default=float("nan"),
        )
    )


def run() -> dict:
    t_start = time.time()

    # --- pressure-release reference (the limit) --------------------------------
    roots_pr = PA.analytic_roots(CASE, F_HZ, n_scan=4000)
    tl_pr = PA.analytic_tl(CASE, F_HZ, R_M, Z_RECEIVER, Z_SOURCE, n_scan=4000)
    assert len(roots_pr) == N_MODES_EXPECTED, (
        f"reference mode count {len(roots_pr)} != {N_MODES_EXPECTED}"
    )

    # --- degradation path: geometric thickness sweep ---------------------------
    h_path = list(np.geomspace(H_MAX, H_MIN, N_STEPS))
    steps: list[dict] = []
    prev_dev = float("inf")
    for h in h_path:
        ice = PA.IcePlate(young_Pa=E_PA, thickness_m=h, rho_kg_m3=RHO_ICE, nu=NU)
        roots = PA.analytic_roots(CASE, F_HZ, ice=ice, n_scan=4000)
        tl = PA.analytic_tl(CASE, F_HZ, R_M, Z_RECEIVER, Z_SOURCE, ice=ice, n_scan=4000)
        dev = max_rel_dev_kr(roots, roots_pr)
        steps.append(
            {
                "thickness_m": h,
                "young_modulus_Pa": E_PA,
                "rho_ice_kg_m3": RHO_ICE,
                "poisson_ratio": NU,
                "flexural_rigidity_Nm": ice.flexural_rigidity,
                "mass_per_area_kg_m2": ice.mass_per_area,
                "top_admittance_scale_1_over_m": (
                    1.0 / abs(ice.top_admittance(2.0 * math.pi * F_HZ,
                                                 complex(roots[0], 0.0),
                                                 CASE.rho_water_kg_m3))
                ),
                "n_modes": len(roots),
                "k_r": roots,
                "tl_residue_db": tl["tl_db"],
                "tl_change_vs_pressure_release_db": tl["tl_db"] - tl_pr["tl_db"],
                "max_rel_dev_kr": dev,
                "monotonic_step": dev <= prev_dev + MONO_TOL,
            }
        )
        prev_dev = dev

    # --- limit (thinnest plate) -----------------------------------------------
    limit = steps[-1]
    limit_rel_err = limit["max_rel_dev_kr"]
    tl_limit_dev_db = abs(limit["tl_change_vs_pressure_release_db"])

    # --- monotonicity over the whole path --------------------------------------
    devs = [s["max_rel_dev_kr"] for s in steps]
    monotonic = all(
        devs[i + 1] <= devs[i] + MONO_TOL for i in range(len(devs) - 1)
    )
    all_modes = all(s["n_modes"] == N_MODES_EXPECTED for s in steps)

    # --- observed scaling order (log-log slope of dev vs h) ---------------------
    logh = np.log10(np.array([s["thickness_m"] for s in steps]))
    logd = np.log10(np.array(devs))
    slope = float(np.polyfit(logh, logd, 1)[0])

    # --- criteria (machine-judged) ----------------------------------------------
    criteria = {
        "C1_limit_relative_error_lt_1e-6": {
            "requirement": (
                f"at the thinnest plate (h={H_MIN:.1e} m) the max relative "
                "deviation of k_r from the pressure-release limit is < 1e-6"
            ),
            "measured": limit_rel_err,
            "threshold": LIMIT_REL_ERR,
            "verdict": "PASS" if limit_rel_err < LIMIT_REL_ERR else "FAIL",
        },
        "C2_all_5_modes_reported": {
            "requirement": (
                f"all {N_MODES_EXPECTED} trapped modes are reported at every "
                "degradation step"
            ),
            "measured": all_modes,
            "n_modes_each_step": [s["n_modes"] for s in steps],
            "verdict": "PASS" if all_modes else "FAIL",
        },
        "C3_degradation_path_monotonic": {
            "requirement": (
                "the max relative deviation is non-increasing as h decreases "
                "(each step <= previous step)"
            ),
            "measured": monotonic,
            "max_ratio_consecutive": float(
                max(devs[i] / devs[i + 1] for i in range(len(devs) - 1))
            ),
            "verdict": "PASS" if monotonic else "FAIL",
        },
    }

    ev = {
        "id": "elastic_limit",
        "requirement": (
            "elastic ice cover: the plate top boundary degrades monotonically to "
            "the pressure-release limit as h -> 0, with limit relative error "
            "< 1e-6, all 5 modes reported, and a monotonic degradation path"
        ),
        "case": CASE.to_dict(),
        "frequency_hz": F_HZ,
        "receiver_range_m": R_M,
        "receiver_depth_m": Z_RECEIVER,
        "source_depth_m": Z_SOURCE,
        "expected_mode_count": N_MODES_EXPECTED,
        "reference_pressure_release": {
            "k_r": roots_pr,
            "tl_residue_db": tl_pr["tl_db"],
        },
        "degradation_path": steps,
        "limit": {
            "thickness_m": limit["thickness_m"],
            "max_rel_dev_kr": limit_rel_err,
            "abs_tl_deviation_db": tl_limit_dev_db,
            "n_modes": limit["n_modes"],
        },
        "observed_scaling_order": {
            "loglog_slope_dev_vs_h": slope,
            "note": (
                "dev ~ h^1 (slope ~ 1): the root shift is first order in "
                "1/m ~ rho_i h / rho_w, the mass-loading weight of the plate"
            ),
        },
        "criteria": criteria,
        "meta": {
            "git_commit": git_commit(),
            "module_sha256": module_sha256(),
            "driver_sha256": driver_sha256(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "run_time_s": round(time.time() - t_start, 3),
        },
    }
    return ev


def make_figure(ev: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = ev["degradation_path"]
    h = [s["thickness_m"] for s in steps]
    krs = [s["k_r"] for s in steps]
    devs = [s["max_rel_dev_kr"] for s in steps]
    pr = ev["reference_pressure_release"]["k_r"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # left: modal wavenumbers vs thickness (degradation path)
    for m in range(ev["expected_mode_count"]):
        ax1.semilogx(
            h, [k[m] for k in krs], "-o", ms=3.5, lw=1.2, label=f"mode {m + 1}"
        )
        ax1.axhline(pr[m], color="0.6", ls="--", lw=0.8)
    ax1.set_xlabel("ice thickness h [m]")
    ax1.set_ylabel("trapped-mode wavenumber $k_r$ [1/m]")
    ax1.set_title("degradation path: $k_r(h) \\to k_r^{\\mathrm{PR}}$")
    ax1.legend(fontsize=8, ncol=2)

    # right: max relative deviation vs thickness (log-log, linear scaling)
    ax2.loglog(h, devs, "-o", ms=4, lw=1.4, label="max rel. dev. $k_r$")
    ax2.axhline(ev["criteria"]["C1_limit_relative_error_lt_1e-6"]["threshold"],
                color="r", ls="--", lw=1.0, label="C1 threshold $10^{-6}$")
    ax2.set_xlabel("ice thickness h [m]")
    ax2.set_ylabel("$\\max_m |k_{r,m}-k_{r,m}^{\\mathrm{PR}}|/k_{r,m}^{\\mathrm{PR}}$")
    ax2.set_title(
        f"limit rel. err. = {ev['limit']['max_rel_dev_kr']:.2e} "
        f"(slope {ev['observed_scaling_order']['loglog_slope_dev_vs_h']:.2f})"
    )
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = OUT / "fig_elastic_limit.png"
    fig.savefig(out, dpi=150)
    return out


if __name__ == "__main__":
    ev = run()
    (OUT / "elastic_limit.json").write_text(
        json.dumps(ev, indent=2, sort_keys=True) + "\n"
    )
    fig = make_figure(ev)
    print(f"wrote {OUT / 'elastic_limit.json'}")
    print(f"wrote {fig}")
    for key, c in ev["criteria"].items():
        print(f"  {key}: {c['verdict']}  (measured {c['measured']})")
