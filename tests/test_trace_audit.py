"""Contract tests for the KPI-TRACE-100 audit toolkit (``tools/trace_audit``).

These tests are database-free by construction: the measurement core takes plain
dicts, so every invariant below is checked on synthetic records whose expected
value is computed by hand in the test body.  The point is to pin the *meaning*
of the KPI -- in particular that an empty scope is never 100%, that a trace stub
never stands in for a report artifact, and that a manifest notices a one-byte
edit -- because those are exactly the places where a traceability number can be
inflated without anyone noticing.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.trace_audit import closure, manifest as mf  # noqa: E402
from tools.trace_audit.coverage import coverage, is_terminal, report_level, resolve_stage  # noqa: E402
from tools.trace_audit.cli import main as cli_main  # noqa: E402

T0 = dt.datetime(2026, 11, 10, 12, 0, tzinfo=dt.timezone.utc)


def mission(mid, *, status="succeeded", finished=T0, fail_stage=None, result=None, repo="TensorBEM", extra=None):
    rec = {
        "id": mid,
        "repo": repo,
        "status": status,
        "fail_stage": fail_stage,
        "finished_at": finished,
        "result": result,
        "report_id": None,
    }
    if extra:
        rec.update(extra)
    return rec


def report(rid, mid, *, status="published", markdown="# ok", figures=None):
    return {"id": rid, "mission_id": mid, "status": status, "markdown": markdown, "figures": figures}


# --------------------------------------------------------------------------- #
# measurement core
# --------------------------------------------------------------------------- #
def test_t1_counts_only_published_reports_with_payload():
    missions = [mission(1), mission(2), mission(3), mission(4)]
    reports = [
        report(10, 1),
        report(11, 2, status="draft"),          # draft: no published artifact
        report(12, 3, markdown="", figures=None),  # published but empty payload
        # mission 4: no report row at all
    ]
    c = coverage(missions, reports)
    assert c["terminal_missions"] == 4
    assert c["report_levels"] == {"REAL": 1, "PARTIAL": 2, "MISSING": 1}
    assert c["T1_report_coverage_pct"] == pytest.approx(25.0)
    assert c["gap_count"] == 3  # three missions lack a REAL artifact


def test_empty_scope_is_undefined_not_complete():
    c = coverage([], [])
    assert c["terminal_missions"] == 0
    assert c["T1_report_coverage_pct"] is None
    assert c["kpi_basis"].startswith("empty scope")


def test_terminal_definition_changes_denominator_but_is_reported():
    missions = [
        mission(1, status="running", finished=T0),        # finished but status not terminal
        mission(2, status="succeeded", finished=None),    # terminal status, not finished
        mission(3, status="succeeded", finished=T0),
    ]
    reports = [report(10, 3)]
    by_finished = coverage(missions, reports, terminal_definition="finished_at")
    by_status = coverage(missions, reports, terminal_definition="terminal_status")
    either = coverage(missions, reports, terminal_definition="either")
    assert by_finished["terminal_missions"] == 2 and by_finished["T1_report_coverage_pct"] == pytest.approx(50.0)
    assert by_status["terminal_missions"] == 2 and by_status["T1_report_coverage_pct"] == pytest.approx(50.0)
    assert either["terminal_missions"] == 3 and either["T1_report_coverage_pct"] == pytest.approx(100 / 3, abs=1e-3)
    with pytest.raises(KeyError):
        is_terminal(missions[0], "nonsense")


def test_fail_stage_is_recovered_from_result_json_and_counted():
    """m18886 regression: the column was null while the JSON knew the stage."""
    result = {"evidence": {"checks": {"fail_stage": "llm_error", "reason": "no finish call"}}, "headline": "未完成"}
    m = mission(7, status="failed", fail_stage=None, result=result)
    stage, source = resolve_stage(m)
    assert (stage, source) == ("llm_error", "result.fail_stage")
    c = coverage([m], [])
    assert c["failed_missions"] == 1 and c["failed_with_stage"] == 1
    assert c["T2_stage_completeness_pct"] == pytest.approx(100.0)
    assert c["stage_column_null_json_present"] == 1
    # a headline alone is not a machine-readable stage
    _, src2 = resolve_stage(mission(8, status="failed", result={"headline": "未完成"}))
    assert src2 == "headline_only"
    assert coverage([mission(8, status="failed", result={"headline": "未完成"})], [])["T2_stage_completeness_pct"] == 0.0


def test_gap_ledger_is_deterministic_and_severity_sorted():
    missions = [mission(5, status="failed"), mission(4, status="succeeded"), mission(6, status="failed", fail_stage="gate")]
    reports = [report(10, 6)]
    a = coverage(missions, reports)["gaps"]
    b = coverage(list(reversed(missions)), reports)["gaps"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # double-gap (no artifact + no stage) sorts before single-gap entries
    assert a[0]["gap_kinds"] == ["fail_stage_unrecorded", "no_report_artifact"]
    assert a[0]["mission_id"] == 5
    assert a[0]["gap_kinds"] == ["fail_stage_unrecorded", "no_report_artifact"]


def test_report_id_pointer_is_audited_because_it_is_not_maintained():
    missions = [mission(1, extra={"report_id": None}), mission(2, extra={"report_id": 99})]
    c = coverage(missions, [report(99, 2)])
    assert c["report_id_pointer"]["non_null"] == 1
    assert c["report_id_pointer"]["null"] == 1


def test_window_filter_uses_finished_at():
    missions = [
        mission(1, finished=T0),
        mission(2, finished=T0 - dt.timedelta(days=40)),
    ]
    c = coverage(missions, [report(10, 1)], since=T0 - dt.timedelta(days=30))
    assert c["terminal_missions"] == 1 and c["T1_report_coverage_pct"] == pytest.approx(100.0)


def test_report_level_prefers_a_real_artifact_over_a_later_draft():
    rows = [report(1, 3, status="draft"), report(2, 3)]
    assert report_level(rows) == "REAL"
    assert report_level([report(1, 3, status="draft")]) == "PARTIAL"
    assert report_level([]) == "MISSING"


# --------------------------------------------------------------------------- #
# closure stubs must never inflate the KPI
# --------------------------------------------------------------------------- #
def test_stub_is_traceable_only_with_a_real_report_artifact():
    m = mission(11)
    assert closure.build_stub(m, [report(1, 11)])["verdict"] == "TRACEABLE"
    partial = closure.build_stub(m, [report(1, 11, status="draft")])
    assert partial["verdict"] == "GAP" and partial["gap_reasons"] == ["no_report_artifact(report_level=PARTIAL)"]
    missing = closure.build_stub(m, [])
    assert missing["verdict"] == "GAP"
    # stubs are self-pinning
    assert missing["stub_sha256"] == closure.build_stub(m, [])["stub_sha256"]


def test_stub_flags_a_failed_mission_without_stage_even_when_report_exists():
    m = mission(12, status="failed", fail_stage=None, result={"headline": "x"})
    stub = closure.build_stub(m, [report(1, 12)])
    assert stub["verdict"] == "GAP"
    assert stub["gap_reasons"] == ["fail_stage_unrecorded"]
    s = closure.summarise([stub])
    assert s["gap"] == 1 and s["traceable_pct"] == 0.0


def test_stub_summary_of_empty_ledger_is_undefined():
    assert closure.summarise([])["traceable_pct"] is None


# --------------------------------------------------------------------------- #
# content-addressed manifest
# --------------------------------------------------------------------------- #
def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    (tmp_path / "a.md").write_text("report A\n", encoding="utf-8")
    (tmp_path / "b.json").write_text('{"k": 1}\n', encoding="utf-8")
    entries = [
        mf.entry_for_file(tmp_path, tmp_path / "a.md", kind="report"),
        mf.entry_for_file(tmp_path, tmp_path / "b.json", kind="data"),
    ]
    man = mf.build_manifest(entries, scope="test", generated_by="pytest")
    assert man["count"] == 2
    assert [e["path"] for e in man["entries"]] == ["a.md", "b.json"]  # sorted
    assert mf.verify_manifest(man, tmp_path)["ok"]

    (tmp_path / "a.md").write_text("report a\n", encoding="utf-8")  # one byte, one case
    bad = mf.verify_manifest(man, tmp_path)
    assert not bad["ok"]
    assert any(f["problem"] == "digest" and f["path"] == "a.md" for f in bad["findings"])

    (tmp_path / "b.json").unlink()
    missing = mf.verify_manifest(man, tmp_path)
    assert any(f["problem"] == "missing" and f["path"] == "b.json" for f in missing["findings"])


def test_manifest_rejects_duplicate_paths_and_detects_dropped_entry(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    entry = mf.entry_for_file(tmp_path, tmp_path / "a.md", kind="report")
    with pytest.raises(ValueError):
        mf.build_manifest([entry, dict(entry)], scope="t", generated_by="pytest")

    man = mf.build_manifest([entry], scope="t", generated_by="pytest")
    shortened = dict(man)
    shortened["entries"] = []
    result = mf.verify_manifest(shortened, tmp_path)
    assert not result["ok"]
    assert any(f["problem"] == "head" for f in result["findings"])
    assert any(f["problem"] == "count" for f in result["findings"])


# --------------------------------------------------------------------------- #
# CLI: offline path + regression gate exit codes
# --------------------------------------------------------------------------- #
def _export(tmp_path, missions, reports):
    mp = tmp_path / "missions.json"
    rp = tmp_path / "reports.json"
    def enc(rows):
        return json.dumps(
            [
                {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
                for row in rows
            ]
        )

    mp.write_text(enc(missions), encoding="utf-8")
    rp.write_text(enc(reports), encoding="utf-8")
    return str(mp), str(rp)


def test_cli_audit_offline_and_gate_exit_codes(tmp_path, capsys):
    now = dt.datetime.now(dt.timezone.utc)
    missions = [
        mission(1, finished=now - dt.timedelta(hours=2)),
        mission(2, finished=now - dt.timedelta(hours=3)),
    ]
    reports = [report(10, 1), report(11, 2)]
    mp, rp = _export(tmp_path, missions, reports)
    out = tmp_path / "audit.json"
    assert cli_main(["audit", "--missions-json", mp, "--reports-json", rp, "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["definitions"]["either"]["T1_report_coverage_pct"] == pytest.approx(100.0)
    assert payload["source"] == "json"

    # 100% in the trailing week -> gate passes at target 100
    assert cli_main(["gate", "--missions-json", mp, "--reports-json", rp, "--target", "100", "--window-days", "7"]) == 0
    # one mission loses its artifact -> gate must go red, not silently pass
    reports = [report(10, 1)]
    mp2, rp2 = _export(tmp_path, missions, reports)
    assert cli_main(["gate", "--missions-json", mp2, "--reports-json", rp2, "--target", "100", "--window-days", "7"]) == 1
    # empty window is UNKNOWN, never a pass
    mp3, rp3 = _export(tmp_path, [], [])
    assert cli_main(["gate", "--missions-json", mp3, "--reports-json", rp3, "--window-days", "1"]) == 2


def test_cli_stub_writes_jsonl_ledger(tmp_path, capsys):
    missions = [mission(1), mission(2)]
    reports = [report(10, 1)]
    mp, rp = _export(tmp_path, missions, reports)
    ledger = tmp_path / "stubs.jsonl"
    summary = tmp_path / "summary.json"
    assert cli_main(["stub", "--missions-json", mp, "--reports-json", rp, "--out", str(ledger), "--summary", str(summary)]) == 0
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [r["mission_id"] for r in rows] == [1, 2]
    s = json.loads(summary.read_text(encoding="utf-8"))
    assert s["stubs"] == 2 and s["traceable"] == 1


def test_cli_verify_fails_on_drift(tmp_path):
    (tmp_path / "x.md").write_text("v1", encoding="utf-8")
    # build a manifest over a path inside the repo tree so verify resolves it
    target = REPO_ROOT / "artifacts/kpi_trace_100/_pytest_probe.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("v1", encoding="utf-8")
    man_path = tmp_path / "MANIFEST.json"
    assert cli_main(["manifest", "--paths", str(target.relative_to(REPO_ROOT)), "--out", str(man_path)]) == 0
    assert cli_main(["verify", str(man_path)]) == 0
    target.write_text("v2", encoding="utf-8")
    assert cli_main(["verify", str(man_path)]) == 1
    target.unlink()