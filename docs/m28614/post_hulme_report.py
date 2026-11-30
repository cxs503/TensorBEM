#!/usr/bin/env python3
"""Publish the m28614 Hulme-hemisphere progress report to the platform API."""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
MD = ROOT / "docs/m28614/report_hulme_hemisphere.md"
FIG = ROOT / "docs/m28614/hulme_comparison_figure.png"


def post(path, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def main():
    login = post("/auth/login", {"username": USER, "password": PASS})
    token = login.get("access_token") or login.get("token")
    md = MD.read_text()
    png_b64 = base64.b64encode(FIG.read_bytes()).decode()
    payload = {
        "title": "Hulme 浮半球辐射/绕射验证面落地（R69 补派·m28614）："
                 "comparison.jso 工件 + 6 工况 RAO/附加质量/阻尼 <3%",
        "summary": (
            "TensorBEM 浮半球（Hulme 1982 JFM 121:443-463）辐射/绕射验证面落地："
            "case mesh（1024 常值面板）上 6 个 ka 工况（0.2-2.0）全量重跑（集群 cj6750，"
            "确定性无随机种子），新增派生量垂荡/纵荡运动 RAO（闭式从 (A,B,F) 表导出），"
            "产出 benchmarks/hulme_hemisphere/comparison.json。"
            "最差 |相对误差| = 1.15%（B33@ka=2.0），全部 6 量 <3%，"
            "远小于任务 15% 门与 case-pool 5% 门；判定 PASS。"
            "几何前置（|V_mesh/V_exact-1|<2%、|A_wp/(πa²)-1|<2%）与参考自收敛"
            "（96→144 项漂移 6.5e-5）一并入证。"
        ),
        "scenario_key": "bem_hulme_hemisphere_verification",
        "mission_id": 28614,
        "tags": ["TensorBEM", "hulme-hemisphere", "radiation", "diffraction",
                 "rao", "added-mass", "damping", "benchmark", "verification",
                 "r69"],
        "markdown": md,
        "figures": [{
            "name": "hulme_comparison_figure.png",
            "caption": ("(a) 比较曲线：A33/B33/|Fz|/|Fx|/垂荡·纵荡 RAO 的 "
                        "BEM（1024 面板）vs Hulme 参考随 ka 变化，及各量最差 "
                        "相对误差 vs ka（15% 门红线）；"
                        "(b) 场量云图：ka=1.0、256 面板上纵荡/垂荡辐射势 |φ| "
                        "与相位在湿半球面的三维分布（纵荡前后反对称、垂荡轴对称）。"),
            "png_base64": png_b64,
        }],
    }
    resp = post("/tensor/reports", payload, token)
    print("POST /tensor/reports ->", json.dumps(resp, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
