"""CLI for the KPI-TRACE-100 audit (see ``tools/trace_audit/__init__.py``)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from . import closure, db, manifest as mf
from .coverage import TERMINAL_DEFS, coverage as coverage_fn, index_reports, is_terminal

REPO_ROOT = Path(__file__).resolve().parents[2]
ART_DIR = REPO_ROOT / "artifacts/kpi_trace_100"


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes, sha256={mf.sha256_file(path)})")


def _load_source(args) -> tuple[list[dict], list[dict]]:
    if args.missions_json:
        missions = json.loads(Path(args.missions_json).read_text(encoding="utf-8"))
        reports = json.loads(Path(args.reports_json).read_text(encoding="utf-8")) if args.reports_json else []
        return missions, reports
    scope = None if getattr(args, "fleet", False) else args.repo
    conn = db.connect(readonly=True)
    try:
        return db.fetch_missions(conn, scope), db.fetch_reports(conn)
    finally:
        conn.close()


def cmd_audit(args) -> int:
    missions, reports = _load_source(args)
    definitions = args.terminal_def or ["finished_at", "terminal_status", "either"]
    primary = definitions[-1]
    result: dict[str, Any] = {
        "schema": "kpi-trace-100-audit/v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": "json" if args.missions_json else "postgres(read-only)",
        "repo": args.repo,
        "kpi": "KPI-TRACE-100",
        "acceptance": "终态任务 100% 有报告工件可溯",
        "definitions": {},
    }
    for definition in definitions:
        result["definitions"][definition] = coverage_fn(missions, reports, terminal_definition=definition, repo=args.repo)
    if args.fleet:
        result["fleet"] = {}
        for repo in sorted({m.get("repo") for m in missions if m.get("repo")}):
            c = coverage_fn(missions, reports, terminal_definition=primary, repo=repo)
            result["fleet"][repo] = {
                "terminal_missions": c["terminal_missions"],
                "T1_report_coverage_pct": c["T1_report_coverage_pct"],
                "T2_stage_completeness_pct": c["T2_stage_completeness_pct"],
                "report_levels": c["report_levels"],
            }
        fleet_c = coverage_fn(missions, reports, terminal_definition=primary, repo=None)
        result["fleet"]["__ALL__"] = {
            "terminal_missions": fleet_c["terminal_missions"],
            "T1_report_coverage_pct": fleet_c["T1_report_coverage_pct"],
            "T2_stage_completeness_pct": fleet_c["T2_stage_completeness_pct"],
            "report_levels": fleet_c["report_levels"],
            "report_id_pointer": fleet_c["report_id_pointer"],
        }

    now = dt.datetime.now(dt.timezone.utc)
    windows = {
        "all": (None, None),
        "last_30d": (now - dt.timedelta(days=30), None),
        "last_7d": (now - dt.timedelta(days=7), None),
        "last_24h": (now - dt.timedelta(days=1), None),
    }
    result["windows"] = {}
    for name, (since, until) in windows.items():
        c = coverage_fn(missions, reports, terminal_definition=primary, repo=args.repo, since=since, until=until)
        result["windows"][name] = {
            "terminal_missions": c["terminal_missions"],
            "T1_report_coverage_pct": c["T1_report_coverage_pct"],
            "T2_stage_completeness_pct": c["T2_stage_completeness_pct"],
            "report_levels": c["report_levels"],
        }

    t1s = {d: v["T1_report_coverage_pct"] for d, v in result["definitions"].items()}
    vals = [v for v in t1s.values() if v is not None]
    result["definition_sensitivity"] = {
        "T1_by_definition_pct": t1s,
        "spread_pp": round(max(vals) - min(vals), 4) if vals else None,
    }
    out = Path(args.out) if args.out else ART_DIR / "audit.json"
    _dump(out, result)
    primary_cov = result["definitions"][primary]
    print(
        f"primary({primary}) terminal={primary_cov['terminal_missions']} "
        f"T1={primary_cov['T1_report_coverage_pct']}% T2={primary_cov['T2_stage_completeness_pct']}% "
        f"gaps={primary_cov['gap_count']}"
    )
    return 0


def cmd_stub(args) -> int:
    missions, reports = _load_source(args)
    idx = index_reports(reports)
    stubs = []
    for mission in missions:
        if not is_terminal(mission, args.terminal_def):
            continue
        if args.repo and mission.get("repo") != args.repo:
            continue
        stubs.append(closure.build_stub(mission, idx.get(int(mission["id"]), [])))
    stubs.sort(key=lambda s: s["mission_id"])
    out = Path(args.out) if args.out else ART_DIR / "trace_stubs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for stub in stubs:
            fh.write(json.dumps(stub, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes, sha256={mf.sha256_file(out)})")
    summary = closure.summarise(stubs)
    try:
        summary["ledger"] = out.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:  # ledger written outside the worktree (tests)
        summary["ledger"] = str(out)
    summary["ledger_sha256"] = mf.sha256_file(out)
    summary["note"] = "stubs are ledger records; the KPI counts only REAL report artifacts"
    _dump(Path(args.summary) if args.summary else ART_DIR / "stub_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("stubs", "traceable", "gap", "traceable_pct", "gap_reasons")}, ensure_ascii=False))
    return 0


def cmd_manifest(args) -> int:
    entries = []
    for spec in args.paths or ["artifacts/kpi_trace_100"]:
        path = (REPO_ROOT / spec) if not Path(spec).is_absolute() else Path(spec)
        targets = sorted(p for p in path.rglob("*") if p.is_file() and p.name != "MANIFEST.json") if path.is_dir() else [path]
        for target in targets:
            entries.append(mf.entry_for_file(REPO_ROOT, target, kind="report_artifact"))
    man = mf.build_manifest(
        entries,
        scope=args.scope,
        generated_by="tools.trace_audit.cli manifest",
        notes="KPI-TRACE-100 report artifacts: digest identity + chain head",
    )
    _dump(Path(args.out) if args.out else ART_DIR / "MANIFEST.json", man)
    print(f"head={man['head']} count={man['count']}")
    return 0


def cmd_verify(args) -> int:
    payload = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = mf.verify_manifest(payload, REPO_ROOT)
    print(json.dumps({"ok": report["ok"], "checked": report["checked"], "findings": report["findings"][:20]}, ensure_ascii=False))
    return 0 if report["ok"] else 1


def cmd_gate(args) -> int:
    """Regression gate: fail when the trailing window's coverage drops below target.

    The platform cannot be modified from this repository, so the gate is a
    read-only executable that any scheduler/watchdog can call.  It reports the
    numbers it decided on, so a red gate is always explainable.
    """
    missions, reports = _load_source(args)
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=args.window_days)
    c = coverage_fn(missions, reports, terminal_definition=args.terminal_def, repo=args.repo, since=since)
    t1 = c["T1_report_coverage_pct"]
    t2 = c["T2_stage_completeness_pct"]
    verdict = {
        "window_days": args.window_days,
        "repo": args.repo,
        "terminal_missions": c["terminal_missions"],
        "T1_report_coverage_pct": t1,
        "T2_stage_completeness_pct": t2,
        "target": args.target,
        "pass": None if t1 is None else (t1 >= args.target),
        "kpi_basis": c["kpi_basis"],
        "worst_gaps": c["gaps"][: args.top],
    }
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    if verdict["pass"] is None:
        print("GATE: UNDEFINED (empty window) -> treated as FAIL", file=sys.stderr)
        return 2
    return 0 if verdict["pass"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="KPI-TRACE-100 audit: terminal mission -> traceable report artifact")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p, repo_default="TensorBEM"):
        p.add_argument("--repo", default=repo_default, help="repo scope ('*' for the whole fleet)")
        p.add_argument("--missions-json", default=None, help="offline mission export (skips the database)")
        p.add_argument("--reports-json", default=None, help="offline report export")

    p_audit = sub.add_parser("audit", help="measure T1/T2 coverage and dump the gap ledger")
    add_common(p_audit)
    p_audit.add_argument("--terminal-def", nargs="*", default=None, choices=sorted(TERMINAL_DEFS))
    p_audit.add_argument("--fleet", action="store_true", help="also compute per-repo coverage")
    p_audit.add_argument("--out", default=None)
    p_audit.set_defaults(func=cmd_audit)

    p_stub = sub.add_parser("stub", help="write the hash-pinned trace-stub ledger")
    add_common(p_stub)
    p_stub.add_argument("--terminal-def", default="either", choices=sorted(TERMINAL_DEFS))
    p_stub.add_argument("--out", default=None)
    p_stub.add_argument("--summary", default=None)
    p_stub.set_defaults(func=cmd_stub)

    p_man = sub.add_parser("manifest", help="content-address a set of report artifacts")
    p_man.add_argument("--paths", nargs="*", default=None)
    p_man.add_argument("--scope", default="repo=TensorBEM/kpi_trace_100")
    p_man.add_argument("--out", default=None)
    p_man.set_defaults(func=cmd_manifest)

    p_ver = sub.add_parser("verify", help="re-hash a manifest and fail on drift")
    p_ver.add_argument("manifest")
    p_ver.set_defaults(func=cmd_verify)

    p_gate = sub.add_parser("gate", help="regression gate on a trailing window (exit 1 = KPI below target)")
    add_common(p_gate, repo_default="*")
    p_gate.add_argument("--window-days", type=float, default=7.0)
    p_gate.add_argument("--target", type=float, default=100.0)
    p_gate.add_argument("--terminal-def", default="either", choices=sorted(TERMINAL_DEFS))
    p_gate.add_argument("--top", type=int, default=10)
    p_gate.set_defaults(func=cmd_gate)

    args = parser.parse_args(argv)
    if getattr(args, "repo", None) in ("*", ""):
        args.repo = None
    if getattr(args, "fleet", False) and getattr(args, "repo", None) is not None:
        args.repo = args.repo  # fleet export is unfiltered; scope filtering happens per repo
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())