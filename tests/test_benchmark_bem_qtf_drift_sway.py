"""Contract and zero-hand-copy checks for BEM-QTF-DRIFT-SWAY.

These tests do not rerun the expensive BEM solve.  They verify that the
committed result and verdict describe the same predeclared symmetry metric.
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
CASE_DIR = HERE / "benchmarks" / "BEM-QTF-DRIFT-SWAY"


def _load(name: str) -> dict:
    return json.loads((CASE_DIR / name).read_text())


def test_case_pins_the_symmetry_reference_and_tolerance() -> None:
    case = _load("case.json")
    assert case["code"] == "BEM-QTF-DRIFT-SWAY"
    assert case["mission"] == "m33408"
    assert case["round"] == 1
    assert case["ref"][0]["value"] == 0.0
    assert case["reference_check"]["checked_value"] == 0.0
    assert case["tolerance"]["rel_tol"] == pytest.approx(1.0e-3)
    assert case["params"]["wave_angle_deg"] == 0.0
    assert case["params"]["mesh_levels"] == [
        [16, 10],
        [24, 14],
        [34, 20],
        [48, 28],
    ]


def test_results_cover_the_predeclared_mesh_ladder() -> None:
    case = _load("case.json")
    results = _load("results.json")
    assert results["case"] == case["code"]
    assert results["mission_id"] == 33408
    assert [level["level"] for level in results["levels"]] == [
        "coarse",
        "medium",
        "fine",
        "ultra",
    ]
    for level, expected in zip(results["levels"], case["params"]["mesh_levels"]):
        assert [level["n_theta"], level["n_z"]] == expected
        assert len(level["pairs"]) == 4
        assert all(math.isfinite(pair["sway_to_surge_ratio"]) for pair in level["pairs"])


def test_verdict_metric_is_recomputed_from_raw_qtf_entries() -> None:
    results = _load("results.json")
    verdict = _load("verdict.json")
    finest = results["levels"][-1]
    primary = finest["pairs"][1]
    assert (primary["i"], primary["j"]) == (0, 1)
    recomputed = primary["abs_Tyy"] / primary["abs_Txx"]
    assert recomputed == pytest.approx(primary["sway_to_surge_ratio"], rel=1.0e-14)
    assert verdict["got"]["abs_Tyy"] == pytest.approx(primary["abs_Tyy"], rel=1.0e-14)
    assert verdict["got"]["abs_Txx"] == pytest.approx(primary["abs_Txx"], rel=1.0e-14)
    assert verdict["rel_error"]["primary_sway_to_surge_ratio"] == pytest.approx(
        recomputed, rel=1.0e-14
    )
    assert verdict["ref"]["sway_to_surge_ratio"] == 0.0


def test_verdict_is_consistent_with_the_predeclared_threshold() -> None:
    results = _load("results.json")
    verdict = _load("verdict.json")
    ratio = results["primary_sway_to_surge_ratio"]
    tolerance = results["tolerance"]["rel_tol"]
    expected = "PASS" if ratio <= tolerance else "FAIL"
    assert verdict["verdict"] == expected
    assert verdict["headline"].startswith(expected)
    assert verdict["mission_id"] == 33408
    assert verdict["round"] == 1
    assert verdict["repro_cmd"].startswith("PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-SWAY/run.py")
    for artifact in verdict["artifacts"]:
        assert (CASE_DIR / artifact).is_file()


def test_report_headline_matches_verdict() -> None:
    verdict = _load("verdict.json")
    report = (CASE_DIR / "REPORT.md").read_text()
    assert report.splitlines()[0] == f"# {verdict['headline']}"
