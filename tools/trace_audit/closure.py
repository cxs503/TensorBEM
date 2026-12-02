"""Honest closure of the traceability gap: per-mission trace stubs.

A *stub* is not a report.  It is the machine-readable record that says what the
platform already knows about a terminal mission (status, stage, whether a report
artifact resolves) so that a gap can be worked from a ledger instead of from
memory.  The distinction is enforced in code: a stub's ``verdict`` is
``TRACEABLE`` only when the underlying report artifact is ``REAL``; otherwise it
is ``GAP`` and carries the reason.  Stubs therefore never inflate the KPI.
"""
from __future__ import annotations

from typing import Any

from .coverage import failure_reason_present, report_level, resolve_stage
from .manifest import canonical_json, sha256_bytes

STUB_SCHEMA = "trace-stub/v1"


def build_stub(mission: dict[str, Any], report_rows: list[dict[str, Any]]) -> dict[str, Any]:
    mid = int(mission["id"])
    level = report_level(report_rows)
    stage, source = resolve_stage(mission)
    failed = mission.get("status") == "failed"
    reasons: list[str] = []
    if level != "REAL":
        reasons.append(f"no_report_artifact(report_level={level})")
    if failed and not stage:
        reasons.append("fail_stage_unrecorded")
    fin = mission.get("finished_at")
    payload = {
        "schema": STUB_SCHEMA,
        "mission_id": mid,
        "repo": mission.get("repo"),
        "status": mission.get("status"),
        "finished_at": fin.isoformat() if hasattr(fin, "isoformat") else fin,
        "report": {
            "level": level,
            "ids": sorted(int(r["id"]) for r in report_rows if r.get("id") is not None),
            "published": sorted(int(r["id"]) for r in report_rows if r.get("id") is not None and r.get("status") == "published"),
        },
        "stage": {"value": stage, "source": source},
        "failure_reason_present": failure_reason_present(mission),
        "verdict": "TRACEABLE" if not reasons else "GAP",
        "gap_reasons": reasons,
    }
    payload["stub_sha256"] = sha256_bytes(canonical_json(payload).encode("utf-8"))
    return payload


def summarise(stubs: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(stubs)
    traceable = sum(1 for s in stubs if s["verdict"] == "TRACEABLE")
    by_reason: dict[str, int] = {}
    for s in stubs:
        for reason in s["gap_reasons"]:
            head = reason.split("(")[0]
            by_reason[head] = by_reason.get(head, 0) + 1
    return {
        "stubs": total,
        "traceable": traceable,
        "gap": total - traceable,
        "traceable_pct": round(100.0 * traceable / total, 4) if total else None,
        "gap_reasons": dict(sorted(by_reason.items())),
    }