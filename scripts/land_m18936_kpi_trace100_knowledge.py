"""Land the round-2 reusable knowledge for KPI-TRACE-100 (oss_solutions + negative ledger).

Run once after the audit artifacts are final; every sha256 in the evidence blob is
read from the files on disk, never typed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def db_dsn() -> str:
    from tools.trace_audit import db

    return db.dsn()
ART = ROOT / "artifacts/kpi_trace_100"
DSN = os.environ.get("TP_DSN") or db_dsn()  # credentials from the environment only


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    audit = json.loads((ART / "audit.json").read_text(encoding="utf-8"))
    stub = json.loads((ART / "stub_summary.json").read_text(encoding="utf-8"))
    p = audit["definitions"]["either"]
    evidence = {
        "kpi": "KPI-TRACE-100",
        "acceptance": "终态任务 100% 有报告工件可溯",
        "measured": {
            "TensorBEM": {
                "terminal": p["terminal_missions"],
                "T1_strict_pct": p["T1_report_coverage_pct"],
                "T1_loose_pct": p["T1_loose_pct"],
                "T2_stage_pct": p["T2_stage_completeness_pct"],
                "levels": p["report_levels"],
                "gaps": p["gap_count"],
            },
            "fleet": {
                "terminal": audit["fleet"]["__ALL__"]["terminal_missions"],
                "T1_pct": audit["fleet"]["__ALL__"]["T1_report_coverage_pct"],
                "T2_pct": audit["fleet"]["__ALL__"]["T2_stage_completeness_pct"],
                "report_id_non_null": audit["fleet"]["__ALL__"]["report_id_pointer"]["non_null"],
            },
            "windows_T1_pct": {k: v["T1_report_coverage_pct"] for k, v in audit["windows"].items()},
            "definition_spread_pp": audit["definition_sensitivity"]["spread_pp"],
        },
        "verdict": "honest partial: KPI not met; mechanism (measurement + content-addressed ledger + gate) delivered",
        "artifacts": {
            "audit.json": sha(ART / "audit.json"),
            "trace_stubs.jsonl": sha(ART / "trace_stubs.jsonl"),
            "MANIFEST.json": sha(ART / "MANIFEST.json"),
            "dev_report": sha(ROOT / "docs/dev_report_m18936_kpi_trace_100.md"),
        },
        "stub_summary": {k: stub[k] for k in ("stubs", "traceable", "gap", "traceable_pct", "gap_reasons")},
        "snapshot": audit["generated_at"],
    }

    method = (
        "选型（第2轮先调研后实现）：① 开源横向=空 —— oss_inventory 33 行全为 LBM/DEM/SPH，"
        "report/trace/manifest/reproducib 四特征词命中 0；集群 ~/oss-cache 3 仓 201 个 .py 中 sha256/checksum 命中 0、"
        "provenance/attestation 命中 0，无可抄实现（证据 artifacts/kpi_trace_100/oss_scan.json）。"
        "② 方法谱系=按摘要定身份、按重算做验证（W3C PROV-DM/PROV-O 2013 entity-activity；in-toto USENIX Sec 2019 link metadata；"
        "SLSA provenance v1.0 subject digest；RO-Crate 1.1；FAIR Wilkinson 2016；Sandve 2013 规则8），只搬结构不搬策略。"
        "③ 判据机械化：T1=有 published 且有载荷(markdown|figures) 的 tensor_reports 行 / 终态任务（终态=finished_at ∨ status∈终态集，"
        "三口径并行报敏感性）；T1_loose=任意报告行（联合报，防口径漂移）；T2=fail_stage 可从列或 result JSON 取得比例。"
        "④ 防虚报三钉：空作用域返回 null 不返 100%；stub 的 TRACEABLE 仅在报告工件 REAL 时成立且不计入 KPI；"
        "清单 sha256+链头，改一字节即 miss。⑤ 门禁 cli gate 以退出码表达（0过/1破/2未定义）。"
    )
    transfer = (
        "可迁移到任何'终态任务须有工件可溯'的判据（TensorPlatform 侧修复 report_id 死指针后可直接复用本审计器；"
        "换仓只改 --repo）。关键迁移顺序：先用 report_id 之外的关联（tensor_reports.mission_id）定分母/分子，"
        "再报严格+宽松两口径，再把缺口做成内容寻址账（stub）而不是统计数字；否则同一份数据可差 6.3 pp 且无人能核。"
    )

    conn = psycopg.connect(DSN, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO oss_solutions (repo, feature_slug, tag, method, files, conventions, transfer, evidence)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id
                """,
                (
                    "TensorBEM",
                    "KPI-TRACE-100",
                    "round2-method-selection-content-addressed-trace-audit",
                    method,
                    "tools/trace_audit/{coverage,manifest,closure,db,cli,figures,render_report,oss_scan}.py; "
                    "tests/test_trace_audit.py; artifacts/kpi_trace_100/*; docs/dev_report_m18936_kpi_trace_100.md",
                    "KPI 定义必须三方钉死：终态口径(三口径并行)、工件充分条件(published∧有载荷)、缺口记账(内容寻址 stub 不计入 KPI)；"
                    "数据库只读连接(default_transaction_read_only=on)；报告数字全部由 audit.json 程序注入，禁手抄",
                    transfer,
                    json.dumps(evidence, ensure_ascii=False),
                ),
            )
            sol_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO negative_knowledge_ledger
                (entry_id, mission_id, title, hypothesis, falsification_evidence, failure_reason, failure_kind,
                 applicable_conditions, keywords, domain_tags, differentiation_required, source_artifacts,
                 confidence, schema_version, registered_by, status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id
                """,
                (
                    "NK-M18936-TRACE100-POINTER",
                    18936,
                    "m18936：以 tensor_dev_missions.report_id 作追溯判据被证伪（死指针）+ stage 列与 result JSON 不同步",
                    "假设：终态任务的追溯率可由 tensor_dev_missions.report_id 非空率直接度量；失败任务的 fail_stage 读列即可判定'未标'。",
                    json.dumps(
                        {
                            "report_id_non_null_fleet": 84,
                            "fleet_terminal": audit["fleet"]["__ALL__"]["terminal_missions"],
                            "tensorbem_report_id_null": p["report_id_pointer"]["null"],
                            "tensorbem_failed_missions": p["failed_missions"],
                            "tensorbem_failed_stage_from_json_only": p["stage_column_null_json_present"],
                            "fail_stage_sources": p["fail_stage_sources"],
                            "measured_T1_strict": p["T1_report_coverage_pct"],
                            "measured_T1_loose": p["T1_loose_pct"],
                            "definition_spread_pp": audit["definition_sensitivity"]["spread_pp"],
                        },
                        ensure_ascii=False,
                    ),
                    "report_id 在 17561 个终态任务中非空仅 84 条（TensorBEM 904 条全空）→ 以该列为判据会输出 0%；"
                    "TensorBEM 138 条失败终态任务的 fail_stage 列全空，其中 85 条的 stage 只存在于 result JSON"
                    "（前轮 m18886 即如此：列 NULL / JSON=llm_error）；严格/宽松口径差 6.31 pp。",
                    "measurement-instrument-invalid",
                    "任何跨仓追溯/合规 KPI 的分母分子选取；任何读平台 missions 表的 gate；报告欠账统计",
                    "KPI-TRACE-100,KPI,TRACE,report_id,dead-pointer,fail_stage,provenance,tensor_reports,ceiling,mission-traceability,TensorBEM",
                    "platform-traceability",
                    "必须用 tensor_reports.mission_id 关联定覆盖率；stage 需列+result JSON 双读并记录来源；"
                    "严格/宽松两口径同时报，差值即口径风险",
                    "artifacts/kpi_trace_100/audit.json; docs/dev_report_m18936_kpi_trace_100.md; tools/trace_audit/coverage.py",
                    0.9,
                    "nk/v1",
                    "m18936",
                    "active",
                ),
            )
            nk_id = cur.fetchone()[0]
        conn.commit()
        print(json.dumps({"oss_solutions_id": sol_id, "negative_knowledge_id": nk_id, "evidence": evidence}, ensure_ascii=False, indent=1)[:1200])
    finally:
        conn.close()


if __name__ == "__main__":
    main()