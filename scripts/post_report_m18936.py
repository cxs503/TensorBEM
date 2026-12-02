"""Post the m18936 KPI-TRACE-100 report to the platform (figures embedded from artifacts).

Credentials come from the environment (``TENSOR_AGENT_USER`` / ``TENSOR_AGENT_PASS``);
nothing is written to disk except the ephemeral ``/tmp/report.json`` payload.
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")

CAPTIONS = {
    "fig1_fleet_T1_coverage.png": "图1 舰队各仓 KPI-TRACE-100 覆盖率 T1（严格口径：published 且有载荷的报告工件 / 终态任务）；绿虚线=100% 目标，灰点线=舰队均值，TensorBEM 高亮",
    "fig2_levels_stage_windows.png": "图2 左：TensorBEM 报告工件三级（REAL/PARTIAL/MISSING）；中：失败任务 fail_stage 来源分布（列 / result JSON / 仅 headline / 无）；右：T1 随回溯窗（all/30d/7d/24h）的敏感性",
    "fig3_gap_ledger.png": "图3 TensorBEM 缺口账（392 条终态任务）：无报告工件 384、stage 未记录 53、两者兼有 45",
}

TITLE = "KPI-TRACE-100 第2轮：终态任务报告工件溯源审计器（诚实部分分 T1=57.52%，缺口账 392 条全部内容寻址）"
SUMMARY = (
    "第2轮先调研后实现：开源横向无可抄实现（oss_inventory 33 行全为 LBM/DEM/SPH；缓存 201 个 .py 无摘要/溯源层），"
    "改走标准谱系（PROV / in-toto / SLSA / FAIR）只搬结构；落地 tools/trace_audit（只读 KPI 测量 + sha256 清单 + 诚实 stub 账 + "
    "退出码门禁 + 16 契约测试）。实测 TensorBEM 终态 904 条：T1 严格 57.52%、宽松 63.83%、T2 61.59%；舰队 17561 条 T1 46.71%。"
    "KPI 未达成（差 42.48 pp），如实记 honest 部分分；另钉出平台侧 report_id 死指针（17561 条中非空仅 84）与 fail_stage 列/JSON "
    "不同步（BEM 138 条失败中 85 条 stage 只在 JSON，即前轮 m18886『fail_stage=未标』的成因）。"
)


def post(path: str, payload: dict, token: str | None = None) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{API}{path}", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    user = os.environ["TENSOR_AGENT_USER"]
    password = os.environ["TENSOR_AGENT_PASS"]
    login = post("/auth/login", {"username": user, "password": password})
    token = login.get("access_token") or login.get("token") or (login.get("data") or {}).get("access_token")
    if not token:
        raise SystemExit(f"no token in login response keys={list(login)}")

    figures = []
    for png in sorted((ROOT / "artifacts/kpi_trace_100/figures").glob("*.png")):
        figures.append(
            {
                "name": png.name,
                "caption": CAPTIONS.get(png.name, png.name),
                "png_base64": base64.b64encode(png.read_bytes()).decode(),
            }
        )
    payload = {
        "title": TITLE,
        "summary": SUMMARY,
        "scenario_key": "kpi-trace-100-round2",
        "mission_id": 18936,
        "tags": ["KPI-TRACE-100", "traceability", "provenance", "honest-partial", "TensorBEM", "content-addressed", "gate"],
        "markdown": (ROOT / "docs/dev_report_m18936_kpi_trace_100.md").read_text(encoding="utf-8"),
        "figures": figures,
    }
    pathlib.Path("/tmp/report.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    resp = post("/tensor/reports", payload, token)
    print(json.dumps(resp, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()