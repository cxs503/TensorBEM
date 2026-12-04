#!/usr/bin/env python3
"""Build and post the m30133 paper-level progress report."""
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m30133")
fig_b64 = base64.b64encode((ROOT / "artifacts" / "m30133_review_fig.png").read_bytes()).decode()

markdown = r"""
# BEM-WAVE-FLUME 独立复核 R2（mission 30133）—— 结论 PASS

## ① 案例与参考值出处
**案例**：恒定水深波流水槽（flume）线性造波机传递函数（Biesel-Havelock 闭式解），
TensorBEM 代码 `BEM-WAVE-FLUME`。活塞造波机（piston）在 `kh=0.5`、8 面板下的
`H/S`（波高/冲程）须等于闭式解 `H/S = 4 sinh²(kh)/(2kh + sinh(2kh))`。
**参考值**：`0.4993383016`（无量纲，10 位舍入），出处为 Biesel-Havelock 造波机理论
（Biesel & Suquet 1951 / Havelock 1929；Dean & Dalrymple 1991 ch.6），
定位 `docs/wave_flume_wavemaker/study.json` transfer[0] `transfer_analytic`。
**独立复核**：闭式解直接重算 `4·sinh(0.5)²/(1.0+sinh(1.0)) = 0.499338301580737`，
与 10 位参考值相对差 3.86e-11（纯舍入），来源对得上。

## ② 方法与实现
- 接力：`git merge --no-edit agent/m30125`（fast-forward，无冲突）。
- 重跑：`python3 benchmarks/BEM-WAVE-FLUME/run.py`（自包含，从自身位置解析 repo src，
  配置未改动）——BEM 求解器组装有限水深单层法向导数矩阵（Rankine 精确行积分 +
  平滑核 Gauss 求积），解 `(A+I/2)σ=du/dn`，经 Kochin 远场积分与自由面探针两路读远场波幅。
- 独立计算：闭式 `transfer_function('piston',0.5)` 与全扫掠（kh 0.5–3.0 × 8–64 面板 ×
  piston/flap）逐点重算误差。
- 造假检查：`git diff origin/main..HEAD`（round-2 增量）仅改 verdict.json 元信息与报告脚本，
  **参考值与容差未动**；底层 m30110 修复（已在 main）只把 Kochin 积分从中点规则改为与探针
  同款面板 Gauss 求积（0.016%→round-off），有回归测试 `test_kochin_integral_uses_the_same_quadrature_as_the_probe` 守护。

## ③ 计算结果（数字表）
| 量 | 值 |
|---|---|
| BEM `H/S`（kh=0.5, 8 面板, piston） | 0.49933830158073506 |
| 闭式 `H/S`（独立重算） | 0.499338301580737 |
| 相对误差 | 3.890929830424558e-15（0.000%） |
| 容差 | rel_tol 0.01 → **PASS** |
| Kochin 幅值 / 探针幅值 | 0.24966915079036753 / 0.24966915079036758 |
| 两路分歧 | 5.28e-14 |
| 条件数 / 相对残差 | 1.0 / 0.0 |
| 全扫掠最差（flap, kh=3.0, 8 面板） | 0.505% < 3% |
| 最差近场站误差 | 7.93e-05（<0.01%） |

## ④ 结果图
见附图：左=造波机传递函数 BEM 与闭式解全扫掠对比（piston 8/64 面板与 flap），
右=面板收敛（相对误差 vs 闭式解，独立重算）。

## ⑤ 注意点与局限
- 参考值 10 位舍入 vs 闭式全精度差 3.86e-11，属纯舍入，非系统偏差。
- 未做外部文献 PDF 抓取（Biesel & Suquet 1951 原文）；公式与模块 docstring 推导、
  长波质量守恒极限（`H/S→kh`）测试一致。
- 未做跨求解器（Capytaine/NEMOH）对比——本案例为开曲线水槽问题，超出闭体求解器支持几何。
- 知识库（knowledge_base.db 为空）与 free_sources_ledger 无 TensorBEM 造波机冲突条目。

## ⑥ 误差判定
关键量 `H/S`（kh=0.5, 8 面板）vs 闭式基准：**相对误差 3.89e-15，远 < 3%（实为机器精度）**。
全扫掠最差 0.505% < 3%；两路分歧与近场误差均 < 0.01%。**判定：PASS**。
"""

report = {
    "title": "BEM-WAVE-FLUME 独立复核 R2：PASS（Biesel-Havelock 传递函数机器精度复现）",
    "summary": "独立复核官（m30133）不信任 m30125 的 PASS 声明：fast-forward 接力后重跑 run.py 逐位复现 "
               "transfer_bem=0.49933830158073506（rel 3.89e-15）；闭式解独立重算 0.499338301580737 与参考值 "
               "0.4993383016 仅差 3.86e-11（舍入）；git diff 证实 round-2 未动参考值/容差、got 非硬编码（底层 "
               "m30110 为合法 Kochin 求积修复+回归测试）；全扫掠最差 0.505%<3%，21 项测试全绿。结论 PASS。",
    "scenario_key": "BENCH-BEM-WAVE-FLUME",
    "mission_id": 30133,
    "tags": ["benchmark", "independent-review", "BEM", "wavemaker", "Biesel-Havelock", "PASS"],
    "markdown": markdown,
    "figures": [
        {
            "name": "m30133_review_fig.png",
            "caption": "BEM-WAVE-FLUME 独立复核：左=造波机传递函数 BEM vs Biesel-Havelock 闭式解（全扫掠）；右=面板收敛（相对误差，独立重算）",
            "png_base64": fig_b64,
        }
    ],
}

Path("/tmp/report_m30133.json").write_text(json.dumps(report))
print("report written to /tmp/report_m30133.json, size", len(json.dumps(report)))
