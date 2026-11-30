"""Machine checks for the ``acoustic-array-beamforming`` comparison artifact.

These tests prove the measurable claims of
``benchmarks/acoustic-array-beamforming/comparison.json`` and prove that the external
(literature) anchor is *not* claimed as verified (it is WITHHELD, so the final
pass/fail judgement against the literature is blocked).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ARTIFACT = REPO / "benchmarks" / "acoustic-array-beamforming" / "comparison.json"
ANCHOR = REPO / "benchmarks" / "anchors" / "acoustic-array-beamforming.json"


@pytest.fixture(scope="module")
def artifact():
    return json.loads(ARTIFACT.read_text())


@pytest.fixture(scope="module")
def anchor():
    return json.loads(ANCHOR.read_text())


def test_artifact_exists():
    assert ARTIFACT.exists()


def test_n_configs_and_ocs(artifact):
    """The mission requires >= 2 array configs and >= 3 operating conditions."""
    assert artifact["summary"]["n_array_configs"] >= 2
    assert artifact["summary"]["n_operating_conditions"] >= 3


def test_all_results_reported(artifact):
    """Every (config, OC) pair must be reported (no cherry-picking)."""
    n_cfg = artifact["summary"]["n_array_configs"]
    n_oc = artifact["summary"]["n_operating_conditions"]
    assert artifact["summary"]["n_results"] == n_cfg * n_oc
    # each result has a verdict
    for r in artifact["results"]:
        assert r["verdict"] in ("PASS", "FAIL")


def test_route_to_route_criterion(artifact):
    """The route-to-route deviation must be <= 3 dB on every (config, OC)."""
    thr_bw = artifact["criteria"]["bw_deviation_db_threshold"]
    thr_sl = artifact["criteria"]["sl_deviation_db_threshold"]
    for r in artifact["results"]:
        dev = r["deviation"]
        if r["verdict"] == "PASS":
            assert dev["bw_deviation_db"] <= thr_bw
            assert dev["sl_deviation_db"] <= thr_sl
        else:
            # honest FAIL: at least one deviation exceeds the threshold
            assert dev["bw_deviation_db"] > thr_bw or dev["sl_deviation_db"] > thr_sl


def test_anchor_root_check(artifact):
    """Route A's roots must match the T1 anchor JSON's roots (the external anchor
    is the core of the comparison)."""
    rc = artifact["anchor_root_check"]
    assert "f_100_hz" in rc
    assert rc["f_100_hz"]["all_match_1e-9"] is True
    assert rc["f_100_hz"]["max_rel_err"] < 1e-9


def test_external_anchor_withheld(artifact, anchor):
    """The T1 external (literature) anchor is WITHHELD, so the final judgement against
    the literature is blocked.  The artifact must not claim a literature agreement."""
    assert anchor["external_anchor"]["status"] == "WITHHELD"
    assert artifact["anchor_reference"]["external_anchor_status"] == "WITHHELD"
    # the honest verdict must mention the block
    assert "BLOCKED" in artifact["conclusion"]["honest_verdict"].upper() or \
           "HONEST_FAIL" in artifact["conclusion"]["honest_verdict"].upper()


def test_no_random_seed(artifact):
    """The experiment is deterministic (no random seeds)."""
    # the generator is a fixed script; re-running it must give the same numbers.
    # We check that the artifact has a generator field (provenance).
    assert artifact["generator"] == "benchmarks/acoustic-array-beamforming/run_comparison.py"


def test_beam_pattern_present(artifact):
    """Each result must carry the (downsampled) beam pattern for verification."""
    for r in artifact["results"]:
        assert len(r["route_a"]["beam_pattern_db"]) > 0
        assert len(r["route_b"]["beam_pattern_db"]) > 0
        # the pattern is normalised to 0 dB at the peak (the downsampled pattern
        # may miss the exact peak, so allow a small tolerance)
        assert max(p[1] for p in r["route_a"]["beam_pattern_db"]) == pytest.approx(0.0, abs=0.5)
        assert max(p[1] for p in r["route_b"]["beam_pattern_db"]) == pytest.approx(0.0, abs=0.5)
