"""KPI-TRACE-100 measurement core: "terminal mission -> traceable report artifact".

Everything here is a pure function over plain dicts so that the audit can be
unit-tested without a database and re-run against any export.  The database
adapter lives in :mod:`tools.trace_audit.db`.

Two quantities are measured, because the KPI name hides a second failure mode
that the previous round (m18886, ``fail_stage=未标``/``failure_reason=未留``)
exposed:

``T1`` report-artifact coverage
    numerator = terminal missions that resolve to a *published* ``tensor_reports``
    row carrying a payload (markdown or figures); denominator = terminal
    missions.

``T2`` terminal-state provenance completeness
    numerator = *failed* terminal missions with a machine-readable stage;
    denominator = failed terminal missions.  A report that says "failed" without
    a stage is not traceable in the sense the ledger means: the next round
    cannot tell which step to change.

A mission is only charged once for ``T1`` even if several reports exist.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Sequence

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "revoked", "stopped"})

#: Named terminal-state definitions.  Coverage is by definition sensitive to
#: this choice, so the auditor reports the sensitivity explicitly instead of
#: silently picking one.
TERMINAL_DEFS: dict[str, str] = {
    "finished_at": "finished_at IS NOT NULL",
    "terminal_status": "status IN (succeeded, failed, revoked, stopped)",
    "either": "finished_at IS NOT NULL OR status IN (terminal statuses)",
}

REPORT_LEVELS = ("REAL", "PARTIAL", "MISSING")

_JSON_STAGE_KEYS = ("fail_stage",)


def _as_dt(value: Any) -> Any:
    """Accept a datetime or an ISO-8601 string (offline JSON exports)."""
    if value is None or hasattr(value, "isoformat") or not isinstance(value, str):
        return value
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def resolve_stage(mission: dict[str, Any]) -> tuple[str | None, str]:
    """Return ``(stage, source)`` for a mission, column first, then result JSON.

    The platform stores the stage twice (denormalised column and inside
    ``result``); m18886 showed the column can be null while the JSON still knows
    the stage, so both are consulted and the source is recorded.
    """
    stage = _text(mission.get("fail_stage"))
    if stage:
        return stage, "column"
    result = mission.get("result")
    if isinstance(result, dict):
        for holder in (result, result.get("evidence"), (result.get("evidence") or {}).get("checks")):
            if isinstance(holder, dict):
                for key in _JSON_STAGE_KEYS:
                    if _text(holder.get(key)):
                        return _text(holder.get(key)), f"result.{key}"
    headline = _text(mission.get("result_headline") or (result or {}).get("headline") if isinstance(result, dict) else "")
    if headline:
        return None, "headline_only"
    return None, "none"


def failure_reason_present(mission: dict[str, Any]) -> bool:
    result = mission.get("result")
    if isinstance(result, dict):
        checks = result.get("checks") or (result.get("evidence") or {}).get("checks") or {}
        if isinstance(checks, dict) and _text(checks.get("reason")):
            return True
        if _text(result.get("failure_reason")):
            return True
    return bool(_text(mission.get("failure_reason")))


def is_terminal(mission: dict[str, Any], definition: str = "either") -> bool:
    if definition not in TERMINAL_DEFS:
        raise KeyError(f"unknown terminal definition {definition!r}; known: {sorted(TERMINAL_DEFS)}")
    finished = _as_dt(mission.get("finished_at")) is not None
    by_status = mission.get("status") in TERMINAL_STATUSES
    if definition == "finished_at":
        return finished
    if definition == "terminal_status":
        return by_status
    return finished or by_status


def report_level(report_rows: Sequence[dict[str, Any]]) -> str:
    """Classify the best available report artifact for one mission."""
    if not report_rows:
        return "MISSING"
    for row in report_rows:
        if _text(row.get("status")) != "published":
            continue
        has_payload = bool(_text(row.get("markdown"))) or bool(row.get("figures"))
        if has_payload:
            return "REAL"
    return "PARTIAL"


def index_reports(reports: Iterable[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    idx: dict[int, list[dict[str, Any]]] = {}
    for row in reports:
        mid = row.get("mission_id")
        if mid is None:
            continue
        idx.setdefault(int(mid), []).append(row)
    return idx


def coverage(
    missions: Iterable[dict[str, Any]],
    reports: Iterable[dict[str, Any]],
    *,
    terminal_definition: str = "either",
    repo: str | None = None,
    since: Any = None,
    until: Any = None,
) -> dict[str, Any]:
    """Compute T1/T2 and the gap ledger for one scope.

    ``since``/``until`` filter on ``finished_at`` (both optional, inclusive
    lower bound / exclusive upper bound) for the windowed sensitivity study.
    """
    idx = index_reports(reports)
    terminal: list[dict[str, Any]] = []
    for mission in missions:
        if repo is not None and mission.get("repo") != repo:
            continue
        if not is_terminal(mission, terminal_definition):
            continue
        fin = _as_dt(mission.get("finished_at"))
        if since is not None and (fin is None or fin < since):
            continue
        if until is not None and (fin is not None and fin >= until):
            continue
        terminal.append(mission)

    levels = {"REAL": 0, "PARTIAL": 0, "MISSING": 0}
    any_report_row = 0
    stage_sources: dict[str, int] = {}
    gaps: list[dict[str, Any]] = []
    failed = 0
    failed_with_stage = 0
    failed_with_reason = 0
    pointer_non_null = 0
    stage_col_null_json_present = 0

    for mission in terminal:
        mid = int(mission["id"])
        rows = idx.get(mid, [])
        level = report_level(rows)
        levels[level] += 1
        if rows:
            any_report_row += 1
        stage, source = resolve_stage(mission)
        if mission.get("report_id") is not None:
            pointer_non_null += 1
        if mission.get("status") == "failed":
            failed += 1
            stage_sources[source] = stage_sources.get(source, 0) + 1
            if stage:
                failed_with_stage += 1
            if failure_reason_present(mission):
                failed_with_reason += 1
            if source.startswith("result."):
                stage_col_null_json_present += 1
        if level != "REAL" or (mission.get("status") == "failed" and not stage):
            gaps.append(
                {
                    "mission_id": mid,
                    "status": mission.get("status"),
                    "report_level": level,
                    "report_ids": sorted(int(r["id"]) for r in rows if r.get("id") is not None),
                    "fail_stage": stage,
                    "fail_stage_source": source,
                    "finished_at": fin.isoformat() if hasattr(fin, "isoformat") else fin,
                    "gap_kinds": sorted(
                        kind
                        for kind, on in (
                            ("no_report_artifact", level != "REAL"),
                            ("fail_stage_unrecorded", mission.get("status") == "failed" and not stage),
                        )
                        if on
                    ),
                }
            )

    n = len(terminal)
    t1 = (100.0 * levels["REAL"] / n) if n else float("nan")
    t2 = (100.0 * failed_with_stage / failed) if failed else float("nan")
    return {
        "terminal_definition": terminal_definition,
        "repo": repo,
        "terminal_missions": n,
        "report_levels": levels,
        "T1_report_coverage_pct": round(t1, 4) if n else None,
        "T1_loose_pct": round(100.0 * any_report_row / n, 4) if n else None,
        "T1_loose_definition": "terminal mission resolves to ANY tensor_reports row (any status, payload unchecked)",
        "T2_stage_completeness_pct": round(t2, 4) if failed else None,
        "failed_missions": failed,
        "failed_with_stage": failed_with_stage,
        "failed_with_reason": failed_with_reason,
        "fail_stage_sources": dict(sorted(stage_sources.items())),
        "kpi_basis": (
            "empty scope: coverage is undefined (nan reported as null), not 100%"
            if n == 0
            else "measured"
        ),
        "report_id_pointer": {
            "non_null": pointer_non_null,
            "null": n - pointer_non_null,
            "note": "tensor_dev_missions.report_id is the denormalised report pointer; a gate reading it must know it is not maintained",
        },
        "stage_column_null_json_present": stage_col_null_json_present,
        "gap_count": len(gaps),
        "gaps": sorted(gaps, key=lambda g: (-len(g["gap_kinds"]), g["mission_id"])),
    }