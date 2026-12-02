# KPI-TRACE-100 · 谱系追溯：终态任务 → 可溯报告工件（m18936，第 2 轮）

**锚点**：`KPI-TRACE-100`（功能总账：`title=谱系追溯 100%`，`acceptance=终态任务 100% 有报告工件可溯`）
**仓库**：TensorBEM（`agent/m18936`）· **数据快照**：2026-11-13T18:31:09.820850+00:00 · 来源 `postgres(read-only)`
**裁决**：**honest 部分分（KPI 未达成）** —— T1 = 57.52%（目标 100%），差 42.48 pp。
本轮新增的是**可测量性、可验证性与防虚报机制**，不是把数字做大：KPI 本身仍需 392 个终态任务的所有者补发报告。

前轮 m18886 在本锚点 `honest-FAIL`，失败原因是"模型未调用 finish（终局: llm_error）"，0 次工具调用、无产出发。
本轮第 2 轮法：先做开源横向 + 方法谱系调研，再落地实现，并把"前轮为什么死"变成被测量的对象（见 §4 T2 行）。

---

## 1. 问题设定与基准出处

### 1.1 判据原文（不可改写的验收口径）

总账 `feature_ledger` 行（只读查询，非人工转录）：

| 字段 | 值 |
|---|---|
| `slug` | `KPI-TRACE-100` |
| `title` | 谱系追溯 100% |
| `acceptance` | 终态任务 100% 有报告工件可溯 |
| `status` | `in_progress` |

### 1.2 数据源（benchmark 出处）

判据不是文献数字，而是**平台生产表**，本报告全部数字由 SQL 只读快照现算（`TP_DSN` 会话置 `default_transaction_read_only=on`）：

| 表 | 用途 | 口径 |
|---|---|---|
| `tensor_dev_missions` | 任务终态与 stage | `finished_at`、`status ∈ (succeeded, failed, revoked, stopped)`、`fail_stage`、`result`(jsonb)、`report_id` |
| `tensor_reports` | 报告工件 | `mission_id`、`status='published'`、`markdown`、`figures` |

### 1.3 前轮死法与它的可测量性

m18886 的原始记录（`tensor_dev_missions` id=18886，只读取回）显示：`status=failed`、`fail_stage` 列为 **NULL**、`report_id` 为 **NULL**，而 `result.evidence.checks.fail_stage='llm_error'`、`reason='模型未调用 finish（终局: llm_error）'`、`tool_calls=0`。
即"**stage 只活在 JSON 里，列是空的**"。这不是孤例：TensorBEM 失败任务里 `fail_stage` 列空而 JSON 有值的共 **85** 条（§4 T2 行）。任何只看列的追溯门禁都会把这些任务读成"未标"，这正是前轮被记为 `fail_stage=未标` 的机制来源。

---

## 2. 方法与实现

### 2.1 调研结论（先调研再实现）

**① 开源横向（集群 `~/oss-cache` + `oss_inventory`）**：`oss_inventory` 共 33 行，全部是 LBM/DEM/SPH 求解器；对 `report / trace / manifest / reproducib` 四个特征词的探针命中分别为 [0, 0, 0, 0] 行。镜像侧 3 个仓库逐文件扫描（201 个 `.py`）：`sha256/checksum` 类命中 0 次、`provenance/attestation` 类命中 0 次。**结论：横向无现成"报告工件溯源层"可抄**（`artifacts/kpi_trace_100/oss_scan.json` 为扫描证据，`tools.trace_audit.oss_scan` 可复跑）。这一负面结论与本仓既有记录（`oss_solutions` id=422，"no-bem-cp-repo-in-oss-inventory"）一致：先扫一次，再走标准谱系。

**② 方法谱系（学结构，不搬策略）**：采用"**按摘要定身份、按重算做验证**"这一条公共核：

| 出处 | 借用的结构 | 本实现落点 |
|---|---|---|
| W3C PROV-DM / PROV-O (2013) | artifact 是 entity，其生成是 activity | 报告工件有 `path/sha256/size/kind`，任务号是它的 `mission_ids` |
| in-toto (USENIX Security 2019) | link metadata 对工件摘要签名 | 清单条目以摘要为主键，链头 = 摘要列表的摘要 |
| SLSA provenance v1.0 | provenance 绑定 subject digest | `MANIFEST.json` 的 `entries[].sha256` + `head` |
| RO-Crate 1.1 (2023) | JSON 化科研工件包 | 单文件 `MANIFEST.json`，可被任意脚本消费 |
| FAIR (Wilkinson et al., Sci Data 3:160018, 2016) | F1/A1.1/A2：可定位、可解析、持久标识 | 相对路径 + 摘要 + 可复算，不依赖运行内存 |
| Sandve et al., PLoS Comput Biol 9(10):e1003285 (2013) | 规则 8：一切纳入版本控制 | 报告工件与清单同分支提交 |

### 2.2 判据的机械化定义（本实现的全部"物理"）

- 终态集：`finished_at IS NOT NULL` ∨ `status ∈ {succeeded, failed, revoked, stopped}`；三个命名口径**同时**计算（`finished_at`、`terminal_status`、`either`），口径敏感性显式给出（§5）。
- **T1（报告工件覆盖率，主判据）**：`numerator =` 存在 `tensor_reports` 行且 `status='published'` 且（`markdown` 非空 ∨ `figures` 非空）的终态任务数；`denominator =` 终态任务数。分三级：`REAL`（满足上式）/`PARTIAL`（有行但未发布或空载荷）/`MISSING`（无行）。
- **T1_loose（宽松口径，作敏感性对照）**：只要有任意一行 `tensor_reports` 即计入。
- **T2（终态归因完备率）**：失败终态任务中，`fail_stage` 可从**列或 `result` JSON**（`result.fail_stage` / `result.evidence.fail_stage` / `result.evidence.checks.fail_stage`）取得的比例；来源逐条记录（`column` / `result.fail_stage` / `headline_only` / `none`），因为"只有 headline"不足以让下一轮知道该改哪一步。
- 空洞作用域（n=0）**不返回 100%**，返回 `null` + `kpi_basis="empty scope"`：把"没东西可审"和"全部合规"分开。

### 2.3 代码指针

| 文件 | 职责 |
|---|---|
| `tools/trace_audit/coverage.py` | `coverage()`：T1/T2、级别划分、gap 账（确定性排序）、`resolve_stage()`（列→JSON 回退）、`_as_dt()`（离线 ISO 兼容） |
| `tools/trace_audit/manifest.py` | `sha256_file / canonical_json / build_manifest / verify_manifest`：摘要身份 + 链头 + 篡改/丢失/条数漂移检测 |
| `tools/trace_audit/closure.py` | `build_stub()`：把每个终态任务压成自钉摘要的 stub，`verdict=TRACEABLE` 仅在报告工件为 `REAL` 时成立（**stub 永不计入 KPI**） |
| `tools/trace_audit/db.py` | 只读适配器（`conn.read_only=True`），DSN 取环境变量、不落盘 |
| `tools/trace_audit/cli.py` | `audit / stub / manifest / verify / gate` 五个子命令；`gate` 以退出码表达判据（0 过 / 1 破 / 2 未定义） |
| `tools/trace_audit/oss_scan.py` | 横向调研的可复跑证据 |
| `tools/trace_audit/figures.py`、`render_report.py` | 图与本报告**全部数字**由程序注入（零手抄） |
| `tests/test_trace_audit.py` | 16 个契约测试（无数据库依赖） |

---

## 3. 参数表（无量纲/离散参数完整列出）

| 参数 | 取值 | 说明 |
|---|---|---|
| 终态口径 | `finished_at` / `terminal_status` / `either` | 三口径并行，主口径 `either` |
| KPI 目标 | 100% | 判据原文，不调 |
| 报告级别阈值 | `published` ∧ (markdown≠∅ ∨ figures≠∅) | `REAL` 的唯一充分条件 |
| 时间窗 | all / 30 d / 7 d / 24 h | 趋势与门禁窗口 |
| 门禁窗口 | 7 d（本次运行） | `cli gate --window-days 7 --target 100` |
| 作用域 | TensorBEM（主）+ 18 仓全舰队（对照） | 主口径 `repo='TensorBEM'` |
| 数据快照 | 2026-11-13T18:31:09.820850+00:00 | 只读，`default_transaction_read_only=on` |
| 规模 | TensorBEM n=904；舰队 n=17561 | 终态任务数 |

---

## 4. 对照表（判据逐条打勾/打叉）

### 4.1 主判据对照（TensorBEM，三口径）

| terminal definition | n (terminal) | REAL | PARTIAL | MISSING | T1 (strict) | T1 (loose: any report row) | T2 (stage) |
|---|---|---|---|---|---|---|---|
| `either` | 904 | 520 | 57 | 327 | 57.52% | 63.83% | 61.59% |
| `finished_at` | 904 | 520 | 57 | 327 | 57.52% | 63.83% | 61.59% |
| `terminal_status` | 895 | 516 | 56 | 323 | 57.65% | 63.91% | 61.59% |

### 4.2 验收判据逐条判定

| # | criterion (acceptance) | how measured | value | verdict |
|---|---|---|---|---|
| C1 | 终态任务 100% 有报告工件可溯 | T1 = missions with a REAL published report artifact / terminal missions | 57.52% of 904 | ✗ (short by 42.48 pp) |
| C2 | KPI is machine-measurable (was WITHHELD in round 1) | `python -m tools.trace_audit.cli audit` reproduces this table from the live DB | audit.json sha256 `6201124d79115721…` | ✓ |
| C3 | level partition is complete (no mission double-counted or dropped) | REAL+PARTIAL+MISSING == n | 520+57+327 == 904 | ✓ |
| C4 | gap ledger is closed against the stub ledger | gap_count == n − traceable_stubs | 392 == 904 − 512 | ✓ |
| C5 | every terminal mission resolves to a hash-pinned record | stub ledger + manifest verification | 904 stubs, manifest head `fe8f7854f3a85acb…` | ✓ |
| C6 | stubs cannot inflate the KPI | `tests/test_trace_audit.py::test_stub_is_traceable_only_with_a_real_report_artifact` | test passes | ✓ |
| C7 | an empty scope is never reported as complete | `…::test_empty_scope_is_undefined_not_complete`, gate exits 2 | test passes | ✓ |
| C8 | a breached window turns the gate red | `cli gate --target 100` on live fleet | exit code 1 | ✓ |
| C9 | one edited byte in an artifact is detected | `…::test_manifest_roundtrip_and_tamper_detection` | digest finding | ✓ |

**显式回答"是否 <3% 误差"**：本锚点是**比率型判据**，不是物理量，因此不存在"vs 参考值误差 <3%"的口径；对应的问题是"离 100% 有多远"，实测 **57.52%**，距目标 **42.48 pp**，**不满足**（若按 3% 容忍带，即需 ≥97%，亦不满足）。**KPI 未达成，如实记 honest 部分分。**

### 4.3 舰队横向（同一判据、同一快照）

| repo | n (terminal) | REAL | T1 | T2 |
|---|---|---|---|---|
| TensorData | 4 | 3 | 75.00% | undefined |
| TensorPapers | 618 | 411 | 66.50% | 87.01% |
| TensorIce | 8 | 5 | 62.50% | 50.00% |
| TensorKnowledge | 421 | 256 | 60.81% | 92.86% |
| **TensorBEM** | 904 | 520 | 57.52% | 61.59% |
| ship-platform | 58 | 33 | 56.90% | 0.00% |
| TensorCAD | 585 | 328 | 56.07% | 80.00% |
| TensorDG | 524 | 290 | 55.34% | 59.00% |
| ship-performance-platform | 2884 | 1570 | 54.44% | 27.97% |
| TensorFVM | 780 | 423 | 54.23% | 53.95% |
| TensorDEM | 1362 | 721 | 52.94% | 47.56% |
| TensorFEM | 998 | 523 | 52.40% | 54.09% |
| TensorPhysics | 583 | 295 | 50.60% | 27.73% |
| TensorBench | 8 | 4 | 50.00% | undefined |
| TensorSPH | 752 | 369 | 49.07% | 75.00% |
| TensorLBM | 2401 | 1104 | 45.98% | 38.76% |
| TensorPlatform | 4669 | 1347 | 28.85% | 10.74% |
| Ghost-Repo-XYZ | 2 | 0 | 0.00% | 0.00% |
| **fleet** | 17561 | 8202 | 46.71% | 32.51% |

两处结构性发现（本轮的可复用负面知识）：

1. **`tensor_dev_missions.report_id` 是死指针**：舰队 17561 个终态任务中非空仅 **84** 条（TensorBEM 侧 0 / 904 条非空）。任何以该列为分母/分子的追溯门禁会输出 0%，且"看起来有依据"。正确口径只能走 `tensor_reports.mission_id`。
2. **stage 列与 JSON 双写且不同步**：TensorBEM 失败终态 138 条中，`fail_stage` 列**全为空**，其中 **85** 条的 stage 只能从 `result` JSON 取回；来源分布 `{'headline_only': 43, 'none': 10, 'result.fail_stage': 85}`（`headline_only` = 只有一句结论、无机器可读 stage）。只读列的审计会把前轮 m18886 判成"未标"，与 JSON 中的 `llm_error` 矛盾。

---

## 5. 收敛性与参数敏感性（≥2 分辨率 / ≥2 参数点）

### 5.1 终态口径敏感性（3 个点）

`T1 by definition = {'either': 57.5221, 'finished_at': 57.5221, 'terminal_status': 57.6536}`，极差 **0.1315 pp** → 判据对终态口径不敏感，结论（未达 100%）稳健。

### 5.2 时间窗（4 个分辨率）

| window | n (terminal) | REAL | T1 |
|---|---|---|---|
| all | 904 | 520 | 57.52% |
| last_24h | 244 | 167 | 68.44% |
| last_30d | 904 | 520 | 57.52% |
| last_7d | 554 | 327 | 59.03% |

最近 24 h（68.44%）> 7 d（59.03%）> 全量（57.52%）：季度级回溯里近端更好，说明**新机制在起作用但远未收敛到 100%**；若把 24 h 的 68.44% 当结论即为选择性引用，本报告拒绝该做法。

### 5.3 工件严格度（2 个点）

严格口径 `REAL` = 57.52%；宽松口径 `any report row` = 63.83%；差 **6.31 pp** 对应 `PARTIAL` 的 57 条（有行但未发布/空载荷）。报告数字必须标明口径，否则同一份数据可以差 6.31 pp。

![fig1](figures/fig1_fleet_T1_coverage.png)

![fig2](figures/fig2_levels_stage_windows.png)

---

## 6. 失败模式、工件与复现

### 6.1 复现命令（全部只读，均可重跑）

```bash
export TP_DSN="host=127.0.0.1 port=5432 dbname=tensorplatform user=<ro> password=<ro>"
python -m tools.trace_audit.cli audit --repo TensorBEM --fleet      # → artifacts/kpi_trace_100/audit.json
python -m tools.trace_audit.cli stub  --repo TensorBEM             # → trace_stubs.jsonl + stub_summary.json
python -m tools.trace_audit.cli manifest                            # → MANIFEST.json
python -m tools.trace_audit.cli verify artifacts/kpi_trace_100/MANIFEST.json
python -m tools.trace_audit.cli gate --window-days 7 --target 100    # 破线退出码 1（实测）
python -m tools.trace_audit.oss_scan                                # 横向调研证据
python -m tools.trace_audit.figures && python -m tools.trace_audit.render_report
python -m pytest tests/test_trace_audit.py -q                       # all pass
```

### 6.2 工件

| 工件 | 内容 | sha256 |
|---|---|---|
| `artifacts/kpi_trace_100/audit.json` | 三口径 T1/T2、四窗口、全舰队对照、904 条使命的 gap 账 | `6201124d79115721db0f55852899d8d5c02b3883e3b47816fe6825dcda956a82` |
| `artifacts/kpi_trace_100/trace_stubs.jsonl` | 904 条终态任务 stub（自钉 `stub_sha256`） | `fe8f7854f3a85acbf5803014d3f68af2adc3fef7c3a4b7a2d9e57e07b8409406` |
| `artifacts/kpi_trace_100/stub_summary.json` | stub 账汇总（traceable 512 / gap 392） | `76640637389cfd61e8e0ed9ea026e88c38f577ae03637026ce4abb55110fe1dd` |
| `artifacts/kpi_trace_100/gate_fleet_7d.json` | 舰队 7 d 门禁裁定（exit 1） | `d208568e80957831b97813f1f7dd1bdff1341b3f4ec045df561d7c84cef57a51` |
| `artifacts/kpi_trace_100/gate_tensorbem_7d.json` | TensorBEM 7 d 门禁裁定（exit 1） | `f55411e54bedb31ead02fa641b2851150ecf5cf25168806360280576e4149410` |
| `artifacts/kpi_trace_100/oss_scan.json` | 横向调研证据（33 行清单 + 201 文件扫描） | `7c9880e6cfb71b046ec596a7f1afc2e18e3aa35b8aa345fc3258d9619dc0e686` |
| `artifacts/kpi_trace_100/MANIFEST.json` | 以上工件的内容寻址清单（链头 `head`） | 由 `verify` 复核 |
| `artifacts/kpi_trace_100/figures/*.png` | 图 1–3（数字全部取自 audit.json） | 见 MANIFEST |

### 6.3 失败模式与已知局限（不粉饰）

1. **KPI 未达成**：T1 = 57.52%。差的 384 条任务里 327 条**根本没有报告行**、57 条**有行但未发布/空载荷**。这些任务的报告只能由其所有者撰写；单个仓无权代发，代发即虚报。
2. **本轮交付的是机制而非数字**：`stub` 让 904 条终态任务全部变成可解析、可摘要核对、带诚实裁决的记录，但 stub **明确不计入 KPI**（`test_stub_is_traceable_only_with_a_real_report_artifact` 钉住），因此没有把 392 条缺口洗成合规。
3. **只验证"存在且非空"，不验证"内容真伪"**：T1 判的是报告工件的存在与载荷，报告里的数字是否与基准一致由各锚点的基准判据单独裁（本仓既有 gate 流程），本工具不作背书。
4. **快照性**：所有数字是 2026-11-13T18:31:09.820850+00:00 的只读快照，任务表每日新增，绝对值会漂移；判据口径（§2.2）不漂移。
5. **平台侧缺陷记录而未修**：`report_id` 死指针、stage 列/JSON 不同步属 TensorPlatform 域（本单纪律：不动 TensorPlatform），已作为可复用负面知识登记，供平台侧修复。
6. **门禁是"可被调用"而非"已被调度"**：`cli gate` 以退出码表达判据（空窗返回 2 = 未定义而非通过），但接入调度器需平台侧动作，本仓只提供可执行体与裁定输出。
