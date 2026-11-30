"""Machine checks for the W56 elastic ice-cover limit degradation benchmark.

Pins the physics of the degradation limit:

* the plate Robin coefficient ``m = rho_w omega^2 / (rho_i h omega^2 - D k_r^4)``
  tends to ``+inf`` as ``h -> 0`` (the bending term ``D k_r^4 ~ h^3`` is
  sub-leading), so the plate dispersion ``W = kz vp0 - m v0_kz`` degenerates to
  the pressure-release branch equation ``-v0_kz = 0``;
* every trapped-mode wavenumber therefore converges monotonically to the
  pressure-release value, with limit relative error < 1e-6;
* the committed artifact ``benchmarks/pekeris/elastic_limit.json`` exists and its
  criterion verdicts are self-consistent with an independent recomputation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import tensorbem.pekeris_acoustics as PA  # noqa: E402

CASE = PA.PekerisCase(
    depth_m=100.0,
    c_water_m_s=1500.0,
    c_bottom_m_s=1600.0,
    rho_water_kg_m3=1000.0,
    rho_bottom_kg_m3=1800.0,
)
F_HZ = 100.0
E_PA = 7.0e9
RHO_ICE = 910.0
NU = 0.3
H_MIN = 1.0e-6
H_MAX = 1.5
N_STEPS = 24
ART = REPO / "benchmarks" / "pekeris" / "elastic_limit.json"


def test_plate_admittance_tends_to_pressure_release_as_h_vanishes():
    """m -> +inf as h -> 0: the plate branch degenerates to the pressure-release top."""
    kr = PA.analytic_roots(CASE, F_HZ, n_scan=2000)[0]
    omega = 2.0 * math.pi * F_HZ
    m_thick = PA.IcePlate(young_Pa=E_PA, thickness_m=1.5,
                          rho_kg_m3=RHO_ICE, nu=NU).top_admittance(
        omega, complex(kr, 0.0), CASE.rho_water_kg_m3)
    m_thin = PA.IcePlate(young_Pa=E_PA, thickness_m=H_MIN,
                         rho_kg_m3=RHO_ICE, nu=NU).top_admittance(
        omega, complex(kr, 0.0), CASE.rho_water_kg_m3)
    assert abs(m_thick) < abs(m_thin)          # admittance grows as the plate thins
    assert abs(m_thin) > 1.0e5                 # already deep in the pressure-release regime


def test_plate_dispersion_degenerates_to_pressure_release_branch():
    """W_plate / m -> -v0_kz (the pressure-release branch) as m -> +inf."""
    kz_max = CASE.kz_max(F_HZ)
    kz = 0.5 * kz_max
    kr = math.sqrt(case_k1_sq(F_HZ) - kz * kz)
    Y = CASE.b * _gamma(CASE.k2(F_HZ), kr)
    v0_kz = kz * math.cos(kz * CASE.depth_m) + Y * math.sin(kz * CASE.depth_m)
    vp0 = kz * math.sin(kz * CASE.depth_m) - Y * math.cos(kz * CASE.depth_m)
    # W_plate = kz vp0 - m v0_kz;  W_pr = -v0_kz.  For large m, W_plate/m -> -v0_kz.
    m = 1.0e8
    w_plate = kz * vp0 - m * v0_kz
    assert (w_plate / m) == pytest.approx(-v0_kz, abs=1e-10)  # residual = kz*vp0/m


def case_k1_sq(f: float) -> float:
    return CASE.k1(f) ** 2


def _gamma(k2: float, kr: float) -> float:
    return math.sqrt(max(kr * kr - k2 * k2, 1e-30))


def test_limit_relative_error_is_below_1e6():
    """C1: at the thinnest plate the max relative k_r deviation is < 1e-6."""
    roots_pr = PA.analytic_roots(CASE, F_HZ, n_scan=4000)
    ice = PA.IcePlate(young_Pa=E_PA, thickness_m=H_MIN,
                      rho_kg_m3=RHO_ICE, nu=NU)
    roots = PA.analytic_roots(CASE, F_HZ, ice=ice, n_scan=4000)
    dev = max(abs(a - b) / b for a, b in zip(roots, roots_pr))
    assert dev < 1.0e-6


def test_all_five_modes_reported_on_the_path():
    """C2: every degradation step reports the full 5-mode set."""
    for h in np.geomspace(H_MAX, H_MIN, N_STEPS):
        ice = PA.IcePlate(young_Pa=E_PA, thickness_m=float(h),
                          rho_kg_m3=RHO_ICE, nu=NU)
        assert len(PA.analytic_roots(CASE, F_HZ, ice=ice, n_scan=4000)) == 5


def test_degradation_path_is_monotonic():
    """C3: max relative deviation is non-increasing as h decreases."""
    roots_pr = PA.analytic_roots(CASE, F_HZ, n_scan=4000)
    devs = []
    for h in np.geomspace(H_MAX, H_MIN, N_STEPS):
        ice = PA.IcePlate(young_Pa=E_PA, thickness_m=float(h),
                          rho_kg_m3=RHO_ICE, nu=NU)
        roots = PA.analytic_roots(CASE, F_HZ, ice=ice, n_scan=4000)
        devs.append(max(abs(a - b) / b for a, b in zip(roots, roots_pr)))
    assert all(devs[i + 1] <= devs[i] for i in range(len(devs) - 1))


def test_committed_artifact_matches_module_and_its_own_criteria():
    """The artifact is reproducible from the current module and its verdicts hold."""
    ev = json.loads(ART.read_text())
    assert ev["criteria"], "artifact carries no criteria"
    for key, c in ev["criteria"].items():
        assert c["verdict"] == "PASS", (key, c)

    # C1: the recorded limit relative error is the recomputed one
    roots_pr = PA.analytic_roots(CASE, F_HZ, n_scan=4000)
    ice = PA.IcePlate(young_Pa=E_PA, thickness_m=H_MIN,
                      rho_kg_m3=RHO_ICE, nu=NU)
    roots = PA.analytic_roots(CASE, F_HZ, ice=ice, n_scan=4000)
    dev = max(abs(a - b) / b for a, b in zip(roots, roots_pr))
    assert dev == pytest.approx(ev["limit"]["max_rel_dev_kr"], rel=1e-12)

    # C2: every recorded step has the full mode set
    assert all(s["n_modes"] == 5 for s in ev["degradation_path"])

    # C3: the recorded path is monotonic
    devs = [s["max_rel_dev_kr"] for s in ev["degradation_path"]]
    assert all(devs[i + 1] <= devs[i] for i in range(len(devs) - 1))
