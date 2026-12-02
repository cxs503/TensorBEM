# m29116 交差审计：m18936 · KPI-TRACE-100（谱系追溯 100% · TensorBEM）

**审计方**：board-audit（mission 29116）· **对象**：mission 18936（status=succeeded, accepted=true）
**审计日**：2026-12-02 · **方法**：独立取证 + 独立复算（零手抄，全部数字 SQL/工件溯源）

## 1. 交付物在位核验（分支 agent/m18936，3 commits：a3641f6f / 1913d30b / 4a1e9b49）

| 验收三件套 | 核验结果 |
|---|---|
| run_artifacts 文件 | ✅ 10 个工件在分支 `artifacts/kpi_trace_100/`（audit.json 14940 行、trace_stubs.jsonl 904 行、MANIFEST.json、gate×2、oss_scan、stub_summary、figures×3）；`cli verify` 复跑 `{"ok": true, "checked": 10, "findings": []}` |
| benchmark ref vs got | ⚠️ `tensor_benchmark_cases WHERE anchor_slug='KPI-TRACE-100'` → **0 行**（全表 169 行）。本锚点无 ref/tolerance 判据行；KPI 目标 100% 出自 feature_ledger。实测 T1=57.52%（快照）/ 54.36%（本单独立 SQL 复算）→ KPI 未达成，honest 部分分成立 |
| repro_cmd 可执行 | ✅ 本单复跑：`cli audit --repo TensorBEM --fleet`（只读 DSN）可重跑；`cli verify` ok；`cli gate --window-days 7 --target 100` 退出码 1（破线）、空窗退出码 2（未定义不判过）——与报告 §6.1 一致 |

报告六段（tensor_reports id=17537，published，3 图内嵌）：①问题设定+基准出处 ②方法与实现 ③参数表 ④对照表（C1–C9 逐条打勾/叉）⑤敏感性（3 口径极差 0.13pp、4 时间窗、严格/宽松差 6.31pp）⑥失败模式+工件+repro_cmd —— **六段齐全**。

数字一致性：报告 §4.1/§4.3/§5 全部数字与提交快照 `audit.json`（generated_at 2026-11-13T18:31:09Z）逐项一致（57.5221 / 63.8274 / 61.5942 / gap 392 / fail_stage 来源 43+10+85 / 舰队 17561 行表）。

## 2. 独立复算（审计方自写 SQL + 自写 Python，不复用被审代码）

冻结当前库（24485 missions / 15057 reports 导出）后：

| 路径 | terminal | REAL | T1 |
|---|---|---|---|
| 被审工具 DB 模式（db.fetch_reports） | 1492 | 715 | 47.9223% |
| 被审工具 离线 JSON 模式（含 markdown 文本） | 1492 | 811 | 54.3566% |
| **审计方独立 SQL**（published ∧ (markdown≠∅ ∨ figures≠∅)） | 1492 | **811** | **54.3566%** |

## 3. 实质缺陷（material defects）

**D1（核心测量缺陷，DB 主模式）**：`tools/trace_audit/db.py:22` 选列 `markdown IS NOT NULL AND length(markdown)>0 AS has_markdown`，而 `coverage.py:112` 读 `row.get("markdown")` —— DB 模式下该键不存在，markdown-only 的 published 报告被误判 PARTIAL 而非 REAL。受控实验（同一冻结任务集）差 **96 条 / 6.43pp**，独立 SQL 与离线 JSON 路径互证（811/1492）。交付物全部 DB 模式数字（快照 T1=57.52%、stub traceable=512、gap=392）系统性**低估**。

**D2**：`tests/test_trace_audit.py:46` 直接构造含 `markdown` 键的 dict，绕过 db.py → 16 passed 但抓不到 D1（测试断言的是纯函数，未钉适配器契约）。

**D3**：headline 数字偏离报告自述定义（§2.2 REAL = published ∧ (markdown≠∅ ∨ figures≠∅)）。

**D4**：分支未并入 main（3 commits 悬置）；原工作树目录已删（prunable，git 对象完好）。

**D5**：锚点未登记 benchmark case（0 行）→ 无基准裁判行（与前单 m15177 verdict id=249 同口径，L4 不可判）。

**缓解**：D1 方向保守（低估），KPI 未达成结论与 gate 红判不受影响，无虚报放大；机制面（manifest/stub/gate 退出码/空窗 undefined）全部复跑通过；知识入库在位（oss_solutions id=447、negative_knowledge_ledger id=861）。

## 4. 判级

**L2（独立功能实现）**：真代码 输入→计算→输出（DB/JSON → T1/T2 + 缺口账 + 门禁退出码），16 契约测试，工件可复现。
- 非 L3：无平台集成调用方（报告自认"门禁是可被调用而非已被调度"）。
- 非 L4：锚点无 benchmark case、KPI 未达成（54.36% vs 100%）、主模式测量有实质缺陷。
- 不降 L1：实现真实可运行，缺陷在测量精度而非功能存在性。

## 5. 落表

`tensor_maturity_verdicts` INSERT（repo=TensorBEM, scope='m18936 KPI-TRACE-100', mission_id=29116, level=2, verdict_by=board-audit），evidence 见 `verdict_evidence.json`（含 D1–D5 与缓解项）。maturity_gate 机器复核后 confirmed=消账 / reopened=返修（预期：D1 修复 + 适配器契约测试 + 重出数字前，reopened 合理）。
