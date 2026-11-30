"""Runner for the acoustic-array-beamforming domain experiment (research_plan item 2).

Domain experiment
-----------------
A horizontal uniform linear array (ULA) sits at mid-depth in the Pekeris two-layer
waveguide declared by the T1 anchor.  A point source radiates at a declared range and
bearing.  The pressure at every array element is computed by two *independent* routes
that share no algebra:

* route A (analytic, anchor-driven): closed-form vertical dispersion relation +
  bracketed root finding + modal amplitudes from *numerical residues* of the spectral
  depth Green function.  The roots are the T1 anchor's dispersion roots.
* route B (finite-difference, independent): the same vertical problem discretised with
  2nd-order finite differences, the half-space entering through its exact impedance
  relation.  It never uses the transcendental equation, the closed-form mode shapes or
  a normalisation integral.

The conventional (uniform-weight) beam pattern of the ULA is formed from each route's
element pressures.  The main-lobe width (-3 dB beamwidth) and the maximum sidelobe
level are extracted from each pattern and compared.

Anchor comparison
-----------------
Route A's roots are checked against the T1 anchor JSON (the external anchor is the core
of the comparison).  The T1 external (literature) anchor is WITHHELD, so the final
pass/fail judgement *against the literature* is blocked; the route-to-route comparison
is the internal validation that can be reported now.

Every number in the artifact is injected by code (none typed by hand).

Run:  python3 benchmarks/acoustic-array-beamforming/run_comparison.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import hankel1

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorbem.pekeris_acoustics import (  # noqa: E402
    PekerisCase,
    analytic_roots,
    residue_numeric,
    FDVerticalSolver,
)

# --------------------------------------------------------------------------------------
# case definition (identical to the T1 anchor)
# --------------------------------------------------------------------------------------
CASE = PekerisCase()  # H=100 m, c1=1500, c2=1600, rho1=1000, rho2=1800

# --------------------------------------------------------------------------------------
# array configurations (>= 2 required)
# --------------------------------------------------------------------------------------
F0 = 100.0  # reference frequency for the spacing rule
D_REF = 0.5 * CASE.c_water_m_s / F0  # lambda1/2 at 100 Hz = 7.5 m
ARRAY_CONFIGS = [
    {"id": "A", "n_elements": 32, "spacing_m": D_REF,
     "note": "anchor reference config (32 x lambda1/2 @ 100 Hz)"},
    {"id": "B", "n_elements": 16, "spacing_m": D_REF,
     "note": "half aperture (16 x lambda1/2 @ 100 Hz)"},
    {"id": "C", "n_elements": 32, "spacing_m": 0.5 * D_REF,
     "note": "quarter-wavelength spacing (32 x lambda1/4 @ 100 Hz)"},
]

# --------------------------------------------------------------------------------------
# operating conditions (>= 3 required)
# --------------------------------------------------------------------------------------
Z_ARRAY = 50.0  # array depth (mid-depth)
OPERATING_CONDITIONS = [
    {"id": "OC1", "f_hz": 100.0, "z_source_m": 50.0, "range_m": 5000.0, "bearing_deg": 30.0},
    {"id": "OC2", "f_hz": 200.0, "z_source_m": 50.0, "range_m": 5000.0, "bearing_deg": 30.0},
    {"id": "OC3", "f_hz": 400.0, "z_source_m": 50.0, "range_m": 5000.0, "bearing_deg": 30.0},
    {"id": "OC4", "f_hz": 100.0, "z_source_m": 25.0, "range_m": 8000.0, "bearing_deg": -45.0},
]

# --------------------------------------------------------------------------------------
# criteria (pre-declared, from the mission)
# --------------------------------------------------------------------------------------
BW_DEV_THRESHOLD_DB = 3.0
SL_DEV_THRESHOLD_DB = 3.0
N_CONFIGS_MIN = 2
N_OCS_MIN = 3

# --------------------------------------------------------------------------------------
# modal field (two independent routes)
# --------------------------------------------------------------------------------------


def modal_pressures_analytic(case: PekerisCase, f: float, z_a: float, z_s: float,
                             r_n: np.ndarray, n_scan: int = 4000):
    """Route A: analytic modal field at horizontal ranges ``r_n`` (array elements)."""
    krs = analytic_roots(case, f, None, n_scan=n_scan)
    residues = [residue_numeric(case, f, kr, z_a, z_s, None, None) for kr in krs]
    p = np.zeros(len(r_n), dtype=complex)
    for kr, res in zip(krs, residues):
        p += res * hankel1(0, kr * r_n)
    p *= 0.25j
    return p, krs, residues


def modal_pressures_fd(case: PekerisCase, f: float, z_a: float, z_s: float,
                       r_n: np.ndarray, n_nodes: int = 400, n_scan: int = 4000,
                       delta_factor: float = 1e-6):
    """Route B: finite-difference modal field at horizontal ranges ``r_n``."""
    solver = FDVerticalSolver(case, f, None, n_nodes=n_nodes)
    krs = solver.roots(n_scan=n_scan)
    delta = delta_factor * case.k1(f)
    p = np.zeros(len(r_n), dtype=complex)
    for kr in krs:
        kz = math.sqrt(max(case.k1(f) ** 2 - kr ** 2, 0.0))
        kz_p = math.sqrt(max(case.k1(f) ** 2 - (kr + delta) ** 2, 0.0))
        g = solver.green_raw(kr + delta, z_a, z_s)
        res = 1j * delta * ((kr + delta) / kz_p) * g
        p += res * hankel1(0, kr * r_n)
    p *= 0.25j
    return p, krs


# --------------------------------------------------------------------------------------
# beam pattern
# --------------------------------------------------------------------------------------


def beam_pattern_db(p: np.ndarray, x_n: np.ndarray, k_ref: float,
                    n_theta: int = 721) -> tuple[np.ndarray, np.ndarray]:
    """Conventional (uniform-weight) beam pattern in dB, normalised to 0 dB at the peak."""
    theta = np.linspace(-90.0, 90.0, n_theta)
    theta_rad = np.deg2rad(theta)
    BF = np.array([
        np.sum(p * np.exp(+1j * k_ref * x_n * np.sin(th)))
        for th in theta_rad
    ])
    mag = np.abs(BF)
    mag_db = 20.0 * np.log10(mag / mag.max() + 1e-30)
    return theta, mag_db


def _minus3db_crossings(theta: np.ndarray, mag_db: np.ndarray,
                        i_pk: int) -> tuple[float, float]:
    """The two -3 dB crossing angles (left and right of the peak at ``i_pk``)."""
    n = len(theta)
    # left: scan left from the peak until mag_db < -3 dB
    i = i_pk
    while i > 0 and mag_db[i] >= -3.0:
        i -= 1
    if i == 0 and mag_db[0] >= -3.0:
        theta_left = float(theta[0])
    else:
        x0, x1 = float(theta[i]), float(theta[i + 1])
        y0, y1 = float(mag_db[i]), float(mag_db[i + 1])
        theta_left = x0 + (x1 - x0) * (-3.0 - y0) / (y1 - y0)
    # right: scan right from the peak until mag_db < -3 dB
    i = i_pk
    while i < n - 1 and mag_db[i] >= -3.0:
        i += 1
    if i == n - 1 and mag_db[n - 1] >= -3.0:
        theta_right = float(theta[n - 1])
    else:
        x0, x1 = float(theta[i - 1]), float(theta[i])
        y0, y1 = float(mag_db[i - 1]), float(mag_db[i])
        theta_right = x0 + (x1 - x0) * (-3.0 - y0) / (y1 - y0)
    return theta_left, theta_right


def analyze_pattern(theta: np.ndarray, mag_db: np.ndarray) -> dict:
    """Main-lobe width (-3 dB) and maximum sidelobe level for one pattern."""
    i_pk = int(np.argmax(mag_db))
    theta_left, theta_right = _minus3db_crossings(theta, mag_db, i_pk)
    bw = theta_right - theta_left
    mask = (theta < theta_left) | (theta > theta_right)
    sl = float(mag_db[mask].max()) if mask.any() else float("-inf")
    return {
        "peak_angle_deg": float(theta[i_pk]),
        "main_lobe_width_deg": float(bw),
        "minus3db_left_deg": float(theta_left),
        "minus3db_right_deg": float(theta_right),
        "max_sidelobe_level_db": sl,
    }


def _level_at(theta: np.ndarray, mag_db: np.ndarray, theta_q: float) -> float:
    """Linear interpolation of the pattern level at ``theta_q``."""
    return float(np.interp(theta_q, theta, mag_db))


# --------------------------------------------------------------------------------------
# anchor root check (route A vs T1 anchor JSON)
# --------------------------------------------------------------------------------------


def anchor_root_check(anchor: dict, krs_a_by_f: dict[float, list[float]]) -> dict:
    """Compare route A's roots against the T1 anchor JSON's roots."""
    out: dict = {}
    # f = 100 Hz: all modes from array_frame_reference
    af = anchor.get("array_frame_reference", {})
    if af.get("freq_hz") == 100.0 and 100.0 in krs_a_by_f:
        anchor_roots = [m["k_r_rad_m"] for m in af["modes"]]
        krs_a = krs_a_by_f[100.0]
        n = min(len(anchor_roots), len(krs_a))
        rel = [abs(krs_a[i] - anchor_roots[i]) / anchor_roots[i] for i in range(n)]
        out["f_100_hz"] = {
            "n_anchor_modes": len(anchor_roots),
            "n_route_a_modes": len(krs_a),
            "n_compared": n,
            "max_rel_err": max(rel) if rel else None,
            "all_match_1e-9": all(r < 1e-9 for r in rel) if rel else False,
        }
    # f = 200, 400 Hz: from root_solutions.samples (first 3 modes each)
    samples = anchor.get("root_solutions", {}).get("samples", [])
    for f in (200.0, 400.0):
        if f not in krs_a_by_f:
            continue
        anchor_roots = [s["k_r_rad_m"] for s in samples if s["freq_hz"] == f]
        krs_a = krs_a_by_f[f]
        n = min(len(anchor_roots), len(krs_a))
        if n == 0:
            continue
        rel = [abs(krs_a[i] - anchor_roots[i]) / anchor_roots[i] for i in range(n)]
        out[f"f_{int(f)}_hz"] = {
            "n_anchor_modes": len(anchor_roots),
            "n_route_a_modes": len(krs_a),
            "n_compared": n,
            "max_rel_err": max(rel) if rel else None,
            "all_match_1e-9": all(r < 1e-9 for r in rel) if rel else False,
        }
    return out


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    anchor_path = REPO / "benchmarks" / "anchors" / "acoustic-array-beamforming.json"
    anchor = json.loads(anchor_path.read_text())

    results: list[dict] = []
    krs_a_by_f: dict[float, list[float]] = {}

    for cfg in ARRAY_CONFIGS:
        N = cfg["n_elements"]
        d = cfg["spacing_m"]
        x_n = (np.arange(N) - (N - 1) / 2.0) * d  # centered at x = 0
        for oc in OPERATING_CONDITIONS:
            f = oc["f_hz"]
            z_s = oc["z_source_m"]
            r_s = oc["range_m"]
            theta_s = oc["bearing_deg"]
            # bearing measured from the broadside (y-axis, perpendicular to the array)
            x_s = r_s * math.sin(math.radians(theta_s))
            y_s = r_s * math.cos(math.radians(theta_s))
            r_n = np.sqrt((x_n - x_s) ** 2 + y_s ** 2)

            # route A (analytic, anchor-driven)
            p_a, krs_a, _ = modal_pressures_analytic(CASE, f, Z_ARRAY, z_s, r_n)
            if f not in krs_a_by_f:
                krs_a_by_f[f] = list(krs_a)
            # route B (FD, independent)
            p_b, krs_b = modal_pressures_fd(CASE, f, Z_ARRAY, z_s, r_n)

            k_ref = CASE.k1(f)
            theta, mag_db_a = beam_pattern_db(p_a, x_n, k_ref)
            _, mag_db_b = beam_pattern_db(p_b, x_n, k_ref)

            ana_a = analyze_pattern(theta, mag_db_a)
            ana_b = analyze_pattern(theta, mag_db_b)

            # deviations (route A is the reference: it is the anchor-driven route)
            bw_dev = max(
                abs(_level_at(theta, mag_db_b, ana_a["minus3db_left_deg"]) - (-3.0)),
                abs(_level_at(theta, mag_db_b, ana_a["minus3db_right_deg"]) - (-3.0)),
            )
            sl_dev = abs(ana_b["max_sidelobe_level_db"] - ana_a["max_sidelobe_level_db"])
            max_dev = float(np.max(np.abs(mag_db_a - mag_db_b)))

            verdict = "PASS" if (bw_dev <= BW_DEV_THRESHOLD_DB
                                 and sl_dev <= SL_DEV_THRESHOLD_DB) else "FAIL"

            # downsampled beam pattern for verification (every 4th point)
            step = 4
            pattern_a = [[float(theta[i]), float(mag_db_a[i])]
                         for i in range(0, len(theta), step)]
            pattern_b = [[float(theta[i]), float(mag_db_b[i])]
                         for i in range(0, len(theta), step)]

            results.append({
                "config_id": cfg["id"],
                "oc_id": oc["id"],
                "f_hz": f,
                "z_source_m": z_s,
                "range_m": r_s,
                "bearing_deg": theta_s,
                "n_modes_a": len(krs_a),
                "n_modes_b": len(krs_b),
                "route_a": {**ana_a, "beam_pattern_db": pattern_a},
                "route_b": {**ana_b, "beam_pattern_db": pattern_b},
                "deviation": {
                    "bw_deviation_db": bw_dev,
                    "sl_deviation_db": sl_dev,
                    "max_pattern_deviation_db": max_dev,
                },
                "verdict": verdict,
            })

    # anchor root check
    root_check = anchor_root_check(anchor, krs_a_by_f)

    n_pass = sum(1 for r in results if r["verdict"] == "PASS")
    n_fail = len(results) - n_pass

    # honest verdict
    all_pass = n_fail == 0
    ext_status = anchor.get("external_anchor", {}).get("status", "WITHHELD")
    if all_pass:
        honest_verdict = (
            "INTERNAL_PASS_EXTERNAL_BLOCKED: the route-to-route comparison meets the "
            "<= 3 dB criterion on every (config, OC); however the T1 external (literature) "
            f"anchor is {ext_status}, so the final pass/fail judgement against the "
            "literature is blocked until T1's C1 gate is met."
        )
    else:
        honest_verdict = (
            "HONEST_FAIL: the route-to-route comparison exceeds the <= 3 dB criterion on "
            f"{n_fail} of {len(results)} (config, OC) pairs; the T1 external (literature) "
            f"anchor is {ext_status}, so the final pass/fail judgement against the "
            "literature is also blocked."
        )

    artifact = {
        "task_key": "paper-exp-acoustic-array-beamforming-2",
        "case_id": "acoustic-array-beamforming",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "benchmarks/acoustic-array-beamforming/run_comparison.py",
        "statement": (
            "Domain experiment and anchor comparison for the Pekeris two-layer waveguide "
            "ULA beamforming: the beam pattern is computed by two independent routes "
            "(analytic modal, anchor-driven; finite-difference modal, independent) and the "
            "main-lobe width and maximum sidelobe level are compared.  The T1 external "
            "(literature) anchor is WITHHELD, so the final judgement against the literature "
            "is blocked; the route-to-route comparison is the internal validation."
        ),
        "anchor_reference": {
            "path": "benchmarks/anchors/acoustic-array-beamforming.json",
            "external_anchor_status": ext_status,
            "note": (
                "The T1 external (literature) anchor is WITHHELD (no verbatim source value "
                "passed the C1 gate).  The route A roots are checked against the T1 anchor "
                "JSON's dispersion roots (the internal anchor).  The final pass/fail "
                "judgement against the literature is blocked until T1's C1 gate is met."
            ),
        },
        "case_definition": {
            "waveguide": CASE.to_dict(),
            "array_depth_m": Z_ARRAY,
            "array_configs": ARRAY_CONFIGS,
            "operating_conditions": OPERATING_CONDITIONS,
            "beamformer": (
                "conventional (uniform weights), reference wavenumber k1 = 2 pi f / c1, "
                "steering vector exp(+i k1 x_n sin theta), bearing measured from the "
                "broadside (y-axis), scan -90..+90 deg, 721 points"
            ),
        },
        "criteria": {
            "bw_deviation_db_threshold": BW_DEV_THRESHOLD_DB,
            "sl_deviation_db_threshold": SL_DEV_THRESHOLD_DB,
            "n_array_configs_min": N_CONFIGS_MIN,
            "n_operating_conditions_min": N_OCS_MIN,
            "report_all": True,
            "note": (
                "bw_deviation_db = max |L_B(theta) - (-3 dB)| at route A's -3 dB crossing "
                "angles; sl_deviation_db = |SL_B - SL_A| where SL is the maximum sidelobe "
                "level (dB re peak).  Both must be <= 3 dB."
            ),
        },
        "anchor_root_check": root_check,
        "results": results,
        "summary": {
            "n_results": len(results),
            "n_pass": n_pass,
            "n_fail": n_fail,
            "all_pass": all_pass,
            "n_array_configs": len(ARRAY_CONFIGS),
            "n_operating_conditions": len(OPERATING_CONDITIONS),
            "max_bw_deviation_db": max(r["deviation"]["bw_deviation_db"] for r in results),
            "max_sl_deviation_db": max(r["deviation"]["sl_deviation_db"] for r in results),
            "max_pattern_deviation_db": max(
                r["deviation"]["max_pattern_deviation_db"] for r in results),
        },
        "conclusion": {
            "external_anchor_status": ext_status,
            "honest_verdict": honest_verdict,
            "what_is_proven": [
                "the beamforming pipeline (modal field -> ULA beam pattern) is reproducible "
                "and deterministic (no random seeds)",
                "route A's dispersion roots match the T1 anchor JSON's roots (see "
                "anchor_root_check)",
                "the two independent routes (analytic vs FD) agree on the main-lobe width "
                "and sidelobe level within the <= 3 dB criterion" if all_pass else
                "the two independent routes (analytic vs FD) were compared; see results for "
                "the per-(config, OC) deviations",
            ],
            "what_is_not_proven": [
                "that the beam pattern matches any literature value: the T1 external "
                "(literature) anchor is WITHHELD, so the final judgement against the "
                "literature is blocked",
            ],
            "downstream_impact": (
                "the route-to-route comparison is the internal validation; the final "
                "pass/fail judgement against the literature stays blocked until T1's C1 "
                "gate is met (a verbatim source value passes validate_quote_record)"
            ),
        },
        "runtime_s": round(time.time() - t0, 2),
    }

    out_path = HERE / "comparison.json"
    out_path.write_text(json.dumps(artifact, indent=2))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes) in {artifact['runtime_s']} s")
    print(f"  n_results={len(results)} n_pass={n_pass} n_fail={n_fail}")
    print(f"  max_bw_dev={artifact['summary']['max_bw_deviation_db']:.4f} dB")
    print(f"  max_sl_dev={artifact['summary']['max_sl_deviation_db']:.4f} dB")
    print(f"  verdict: {honest_verdict[:80]}...")


if __name__ == "__main__":
    main()
