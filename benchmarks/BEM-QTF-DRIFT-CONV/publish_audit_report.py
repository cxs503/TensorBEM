#!/usr/bin/env python3
"""m31612 audit: publish the paper-grade report to the platform API.

Reads benchmarks/BEM-QTF-DRIFT-CONV/audit_report.md (final) + the re-run
results.json, embeds the two PNG figures, and POSTs to /tensor/reports.

Run: python3 benchmarks/BEM-QTF-DRIFT-CONV/publish_audit_report.py
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
if not BASE.endswith("/api/v1"):
    BASE = BASE.rstrip("/") + "/api/v1"


def post(path, payload, token=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def login():
    user = os.environ.get("TENSOR_AGENT_USER", "agent")
    password = os.environ.get("TENSOR_AGENT_PASS", "")
    for attempt in range(2):
        body = post("/auth/login", {"username": user, "password": password})
        token = body.get("access_token") or body.get("token")
        if token:
            return token
    return None


def b64(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def main():
    token = login()
    if not token:
        print("FAIL: could not login")
        return 1

    md = (HERE / "audit_report.md").read_text()
    figures = []
    for name in ("fig_qtf_convergence_small.png", "fig_qtf_bem_vs_closed_small.png"):
        p = HERE / name
        if p.exists():
            figures.append({
                "name": name,
                "caption": (
                    "QTF |T_xx| relative error vs mesh level (n_theta), 4 pairs, "
                    "8% tolerance line" if "convergence" in name else
                    "BEM |T_xx| vs closed-form |T_xx| per pair per level"
                ),
                "png_base64": b64(p),
            })

    payload = {
        "title": "独立复核 R1 · BEM-QTF-DRIFT-CONV（m31612 审计 m31567）——最终版",
        "summary": (
            "独立复核官重跑 BEM-QTF-DRIFT-CONV：参考值（MacCamy-Fuchs 闭式）经 "
            "scipy 独立重建逐位一致；m31567 分支仅新增 benchmark 文件无篡改；"
            "独立复核完成：重跑 cj10431（n315，47.8min）逐位复现 m31567 结果（全部 BEM 值 diff=0），ultra 级最差 0.838334% < 8% 容差，PASS 确认；参考值经 scipy 独立重建逐位一致；无篡改。"
        ),
        "scenario_key": "BEM-QTF-DRIFT-CONV",
        "mission_id": "31612",
        "tags": ["benchmark", "independent-review", "TensorBEM", "QTF", "drift"],
        "markdown": md,
        "figures": figures,
    }
    resp = post("/tensor/reports", payload, token=token)
    print("report posted:", json.dumps(resp, ensure_ascii=False)[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
