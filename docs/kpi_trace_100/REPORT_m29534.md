# KPI-TRACE-100 谱系追溯 100% —— 返修轮4（m29534）论文级报告

mission: m29534（kpi-trace-100-r2-rework4）· 前序: m18886(failed/llm_error) → m18936(succeeded, 判 L1) → 本单
仓库: TensorBEM · 分支: agent/m29534 · 生成: 2026-12-02T20:24Z（真库只读复算，零手抄）

## ① 问题设定 + 基准出处

- 总账锚点 `KPI-TRACE-100`（feature_ledger id=5，domain=Platform，source=guide-kpi）：
  验收判据原文「终态任务 100% 有报告工件可溯」；部分达标也留真实数据（标 honest 部分分），
  跑不出 = honest-FAIL 留 fail_stage+failure_reason。
- 前轮 m18936 交付了 `tools/trace_audit` 审计器（16 契约测试 + 真库复算），但交付物只存在于
  未合并分支 agent/m18936（基于 11 月初旧 main），合并树里无 impl_files/entry/run_artifacts，
  maturity_gate 第 4 轮机器复核判 L1（gate_level=1，rework_spawned=29534）。
- 本单目标：把交付物真正落进当前 main 基线的树内，重跑全部工件，补齐 L2 三件套
  （impl_files 非占位实现 + entry 入口 + run_artifacts 真实运行工件），并附 L4 的
  benchmark（ref vs got）与 repro_cmd。
- 基准（ref）出处：KPI 目标值 100%（总账判据）；前轮 m18936 实测值（tensor_dev_missions
  id=18936 result 字段：TensorBEM n=904 T1=57.52% T2=61.59% gaps=392，2026-11-11 口径）。

## ② 方法与实现

实现 = `tools/trace_audit/` 包（9 个模块，全部非占位，随本分支入库）：

| 模块 | 职责 | 关键指针 |
|---|---|---|
| `db.py` | 只读 DB 适配（TP_DSN/TP_PG_*，`default_transaction_read_only=on`） | `connect(readonly=True)` |
| `coverage.py` | 终态判定（3 口径）+ T1/T2 覆盖 + 报告分级 REAL/PARTIAL/MISSING + 缺口账 | `coverage()`, `TERMINAL_DEFS` |
| `closure.py` | 逐任务诚实缺口账（stub）：fail_stage_unrecorded / no_report_artifact | `build_stub()` |
| `manifest.py` | sha256 内容寻址清单 + 漂移校验 | `sha256_file()`, `verify_manifest()` |
| `cli.py` | 入口：audit / stub / manifest / verify / gate（退出码 0/1/2） | `main()` |
| `figures.py` | 由 audit.json 程序化出图（零手抄） | `main()` |
| `render_report.py` | 六段报告渲染 | `render()` |
| `oss_scan.py` | 开源横向调研扫描（oss_inventory 命中统计） | `main()` |
| `__init__.py` | 包说明与 KPI 语义 | — |

- 入口（entry）：`python3 -m tools.trace_audit.cli <audit|stub|manifest|verify|gate>`
- 复现命令（repro_cmd）：`bash scripts/repro_kpi_trace_100.sh`（6 步：契约测试→audit→stub→
  manifest+verify→figures→双 gate；gate 红=退出码 1 属诚实结果，脚本仍判 0）
- 契约测试：`tests/test_trace_audit.py`（16 条，数据库无关：KPI 语义、空作用域=null 不返 100%、
  stub 不抬 KPI、清单篡改/丢条/重复路径检测、gate 退出码 0/1/2）

## ③ 参数表

| 参数 | 取值 | 说明 |
|---|---|---|
| 数据源 | postgres tensorplatform（read-only 事务） | `TP_DSN` 注入，DSN 不落盘 |
| 终态口径 | finished_at / terminal_status / either（主口径） | 三口径全算，敏感性见 §5 |
| 时间窗 | all / last_30d / last_7d / last_24h | 滚动窗，UTC |
| 作用域 | repo=TensorBEM + fleet（全舰队逐仓） | fleet 导出不过滤，逐仓再算 |
| gate 目标 | target=100%，window=7d | 破线退出码 1，空窗退出码 2（未定义不判过） |
| 报告分级 | REAL / PARTIAL / MISSING | 按 tensor_reports 工件完整度 |

## ④ 对照表（ref vs got，逐项）

数字全部程序化提取自 `artifacts/kpi_trace_100/audit.json`（sha256 见 MANIFEST.json），
镜像于 `docs/kpi_trace_100/audit_summary.json`。

| 量 | ref（基准） | got（本单实测 2026-12-02） | 判定 |
|---|---|---|---|
| TensorBEM 终态任务数 | 904（m18936, 11-11） | 1511 | 人群增长 67%（口径一致，either） |
| TensorBEM T1 报告覆盖 | 100%（KPI 目标） | 47.5182% | ✗ 未达标（honest 部分分） |
| TensorBEM T1（前轮对照） | 57.52%（m18936） | 47.5182% | 覆盖下降 10.0pp（新终态任务报告欠账） |
| TensorBEM T2 阶段完整 | 61.59%（m18936） | 62.2739% | +0.68pp |
| TensorBEM 缺口数 | 392（m18936） | 801（MISSING 696 / PARTIAL 97 / REAL 718） | 缺口账全量落盘 trace_stubs.jsonl |
| 舰队 T1 | 100%（KPI 目标） | 43.7869%（n=24722） | ✗ 未达标（honest 部分分） |
| 7d gate（fleet） | pass=True（target 100%） | pass=False（n=1110, T1=21.0811%） | ✗ 红门，退出码 1（诚实） |
| 7d gate（TensorBEM） | pass=True | pass=False（n=68, T1=20.5882%） | ✗ 红门，退出码 1（诚实） |
| 交付物在树（L2 判据） | impl_files+entry+run_artifacts 均在合并树 | 9 模块 + cli 入口 + 10 工件（MANIFEST 8 项 verify ok） | ✓ 达标 |
| 契约测试 | 16 passed | 16 passed（0.27s） | ✓ 达标 |
| 清单漂移校验 | ok=true | ok=true, checked=8, findings=[] | ✓ 达标 |

**是否 <3%（误差判定）**：本单交付物是 KPI 测量器，不存在「计算值 vs 解析基准」的数值误差项；
KPI 本身 vs 100% 目标的差距为 52.48pp（TensorBEM）/ 56.21pp（fleet），**不 <3%，如实记
honest 部分分**——这正是审计器要暴露的欠账，不是实现缺陷。测量器自身的正确性由 16 条契约测试
+ 清单漂移校验 + 前轮/本轮双时点复算（人群 904→1511 单调增长、T1 变化可归因于新终态任务）交叉印证。

## ⑤ 收敛性 / 参数敏感性

- 终态口径敏感性（TensorBEM T1）：either=47.5182 / finished_at=47.5182 / terminal_status=47.0345，
  极差 0.4837pp —— 结论对口径稳健。
- 时间窗敏感性（TensorBEM T1）：all=47.5182 / 30d=47.6286 / 7d=20.5882 / 24h=25.0 ——
  近 7 天新终态任务报告欠账显著（68 条中 53 条 MISSING），是 KPI 破线的主因。
- 舰队横向（top 终态量）：TensorPlatform n=4789 T1=28.7743%；ship-performance-platform
  n=3396 T1=53.563%；TensorLBM T1=42.9041%（完整逐仓表见 audit.json fleet 节）。
- 报告指针健康度：tensor_dev_missions.report_id 非空仅 109/24722（0.44%）——去规范化指针
  未维护，gate 不得依赖该列（audit.json fleet.__ALL__.report_id_pointer 有注记）。

## ⑥ 失败模式与工件

- 前轮死法（本单修复对象）：交付物滞留未合并分支 → 合并树无工件 → gate 判 L1。
  修复：全部交付物 checkout 进当前 main 基线分支并重跑，工件带 2026-12-02 时间戳。
- 已知失败模式（审计器如实暴露，非本单缺陷）：
  1) 793 条终态任务无报告工件（no_report_artifact）；2) 146 条 fail_stage 未记录
  （fail_stage_unrecorded）；3) 近 7 天窗口 T1 仅 20.59%，报告欠账在新增任务上持续累积。
- 工件（run_artifacts，sha256 内容寻址，MANIFEST.json verify ok）：
  - `artifacts/kpi_trace_100/audit.json`（907245 B，sha256=1e315f30…c8b3d）
  - `artifacts/kpi_trace_100/trace_stubs.jsonl`（1511 条诚实缺口账）
  - `artifacts/kpi_trace_100/stub_summary.json` / `MANIFEST.json` / `gate_fleet_7d.json` / `gate_tensorbem_7d.json`
  - `artifacts/kpi_trace_100/figures/fig1..fig3.png`（程序化出图）
  - GitHub 可溯镜像：`docs/kpi_trace_100/`（audit.json、trace_stubs.jsonl、stub_summary.json、
    MANIFEST.json、gate_*.json、audit_summary.json）
- repro_cmd：`bash scripts/repro_kpi_trace_100.sh`（需 TP_DSN 或 TP_PG_* 指向平台库；只读）
- 未做/局限：未改平台侧（零领域语义铁律，TensorPlatform 仓不在本单范围）；KPI 破线的
  根因治理（报告欠账清偿）属后续任务，本单只保证测量与门禁可信。
