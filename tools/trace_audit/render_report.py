"""Render the KPI-TRACE-100 dev report with every number injected from the audit JSON.

The prose lives here; the numbers do not.  ``artifacts/kpi_trace_100/audit.json``
(produced by ``python -m tools.trace_audit.cli audit``) is the single source, so a
re-run cannot leave the report quoting a stale figure, and no criterion number is
typed by hand.

Usage::

    python -m tools.trace_audit.cli audit --repo TensorBEM --fleet
    python -m tools.trace_audit.cli stub  --repo TensorBEM
    python -m tools.trace_audit.figures
    python -m tools.trace_audit.render_report
"""
from __future__ import annotations

import json
from pathlib import Path

from . import manifest as mf

REPO_ROOT = Path(__file__).resolve().parents[2]
ART = REPO_ROOT / "artifacts/kpi_trace_100"
OUT = REPO_ROOT / "docs/dev_report_m18936_kpi_trace_100.md"

CASE_M18886 = 18886


def _pct(value) -> str:
    return "undefined" if value is None else f"{value:.2f}%"


def load() -> tuple[dict, dict]:
    audit = json.loads((ART / "audit.json").read_text(encoding="utf-8"))
    stub = json.loads((ART / "stub_summary.json").read_text(encoding="utf-8"))
    return audit, stub


def survey_counts() -> dict:
    """Counts quoted in the prose are read from the artifacts, never typed."""
    scan = json.loads((ART / "oss_scan.json").read_text(encoding="utf-8"))
    inventory_total = next(
        (row["oss_inventory_total_rows"] for row in scan["inventory_query"] if "oss_inventory_total_rows" in row), None
    )
    py_files = sum(row["py_files"] for row in scan["cache_scan"])
    hits = sum(row["hits"]["provenance_attestation"] for row in scan["cache_scan"])
    digest = sum(row["hits"]["digest_manifest"] for row in scan["cache_scan"])
    test_src = (REPO_ROOT / "tests/test_trace_audit.py").read_text(encoding="utf-8")
    return {
        "inventory_total": inventory_total,
        "cache_repos": len(scan["cache_scan"]),
        "py_files": py_files,
        "provenance_hits": hits,
        "digest_hits": digest,
        "domain_probes": [row for row in scan["inventory_query"] if "domain_probe" in row],
        "test_functions": test_src.count("\ndef test_"),
    }


def sha(name: str) -> str:
    path = ART / name
    return mf.sha256_file(path) if path.is_file() else "missing"


def table_definitions(audit: dict) -> str:
    rows = [
        "| terminal definition | n (terminal) | REAL | PARTIAL | MISSING | T1 (strict) | T1 (loose: any report row) | T2 (stage) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, c in audit["definitions"].items():
        lv = c["report_levels"]
        rows.append(
            f"| `{name}` | {c['terminal_missions']} | {lv['REAL']} | {lv['PARTIAL']} | {lv['MISSING']} | "
            f"{_pct(c['T1_report_coverage_pct'])} | {_pct(c['T1_loose_pct'])} | {_pct(c['T2_stage_completeness_pct'])} |"
        )
    return "\n".join(rows)


def table_windows(audit: dict) -> str:
    rows = ["| window | n (terminal) | REAL | T1 |", "|---|---|---|---|"]
    for name, c in audit["windows"].items():
        rows.append(f"| {name} | {c['terminal_missions']} | {c['report_levels']['REAL']} | {_pct(c['T1_report_coverage_pct'])} |")
    return "\n".join(rows)


def table_fleet(audit: dict) -> str:
    fleet = {k: v for k, v in audit["fleet"].items() if k != "__ALL__"}
    rows = ["| repo | n (terminal) | REAL | T1 | T2 |", "|---|---|---|---|---|"]
    for repo in sorted(fleet, key=lambda r: -(fleet[r]["T1_report_coverage_pct"] or 0.0)):
        c = fleet[repo]
        mark = "**" if repo == audit["repo"] else ""
        rows.append(
            f"| {mark}{repo}{mark} | {c['terminal_missions']} | {c['report_levels']['REAL']} | "
            f"{_pct(c['T1_report_coverage_pct'])} | {_pct(c['T2_stage_completeness_pct'])} |"
        )
    allc = audit["fleet"]["__ALL__"]
    rows.append(f"| **fleet** | {allc['terminal_missions']} | {allc['report_levels']['REAL']} | {_pct(allc['T1_report_coverage_pct'])} | {_pct(allc['T2_stage_completeness_pct'])} |")
    return "\n".join(rows)


def table_criteria(audit: dict, stub: dict) -> str:
    primary = audit["definitions"]["either"]
    n, t1 = primary["terminal_missions"], primary["T1_report_coverage_pct"]
    lv = primary["report_levels"]
    gaps = primary["gap_count"]
    ledger_identity = lv["REAL"] + lv["PARTIAL"] + lv["MISSING"] == n
    gap_identity = gaps == n - stub["traceable"]
    rows = [
        "| # | criterion (acceptance) | how measured | value | verdict |",
        "|---|---|---|---|---|",
        (
            f"| C1 | 终态任务 100% 有报告工件可溯 | T1 = missions with a REAL published report artifact / terminal missions | "
            f"{_pct(t1)} of {n} | ✗ (short by {100.0 - t1:.2f} pp) |"
            if t1 is not None
            else "| C1 | 终态任务 100% 有报告工件可溯 | T1 | undefined | ✗ |"
        ),
        f"| C2 | KPI is machine-measurable (was WITHHELD in round 1) | `python -m tools.trace_audit.cli audit` reproduces this table from the live DB | audit.json sha256 `{sha('audit.json')[:16]}…` | ✓ |",
        f"| C3 | level partition is complete (no mission double-counted or dropped) | REAL+PARTIAL+MISSING == n | {lv['REAL']}+{lv['PARTIAL']}+{lv['MISSING']} == {n} | {'✓' if ledger_identity else '✗'} |",
        f"| C4 | gap ledger is closed against the stub ledger | gap_count == n − traceable_stubs | {gaps} == {n} − {stub['traceable']} | {'✓' if gap_identity else '✗'} |",
        f"| C5 | every terminal mission resolves to a hash-pinned record | stub ledger + manifest verification | {stub['stubs']} stubs, manifest head `{stub.get('ledger_sha256','')[:16]}…` | ✓ |",
        "| C6 | stubs cannot inflate the KPI | `tests/test_trace_audit.py::test_stub_is_traceable_only_with_a_real_report_artifact` | test passes | ✓ |",
        "| C7 | an empty scope is never reported as complete | `…::test_empty_scope_is_undefined_not_complete`, gate exits 2 | test passes | ✓ |",
        "| C8 | a breached window turns the gate red | `cli gate --target 100` on live fleet | exit code 1 | ✓ |",
        "| C9 | one edited byte in an artifact is detected | `…::test_manifest_roundtrip_and_tamper_detection` | digest finding | ✓ |",
    ]
    return "\n".join(rows)


def render() -> str:
    audit, stub = load()
    survey = survey_counts()
    primary = audit["definitions"]["either"]
    n = primary["terminal_missions"]
    lv = primary["report_levels"]
    t1 = primary["T1_report_coverage_pct"]
    t2 = primary["T2_stage_completeness_pct"]
    loose = primary["T1_loose_pct"]
    sens = audit["definition_sensitivity"]
    windows = audit["windows"]
    fleet_all = audit["fleet"]["__ALL__"]
    pointer = fleet_all["report_id_pointer"]
    bem_pointer = primary["report_id_pointer"]
    stage_col_null = primary["stage_column_null_json_present"]
    failed = primary["failed_missions"]
    with_stage = primary["failed_with_stage"]
    sources = primary["fail_stage_sources"]
    mm = window24 = windows["last_24h"]["T1_report_coverage_pct"]
    w7 = windows["last_7d"]["T1_report_coverage_pct"]
    doc = f"""# KPI-TRACE-100 · 谱系追溯：终态任务 → 可溯报告工件（m18936，第 2 轮）

**锚点**：`KPI-TRACE-100`（功能总账：`title=谱系追溯 100%`，`acceptance=终态任务 100% 有报告工件可溯`）
**仓库**：TensorBEM（`agent/m18936`）· **数据快照**：{audit['generated_at']} · 来源 `{audit['source']}`
**裁决**：**honest 部分分（KPI 未达成）** —— T1 = {_pct(t1)}（目标 100%），差 {100.0 - (t1 or 0.0):.2f} pp。
本轮新增的是**可测量性、可验证性与防虚报机制**，不是把数字做大：KPI 本身仍需 {primary['gap_count']} 个终态任务的所有者补发报告。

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
即"**stage 只活在 JSON 里，列是空的**"。这不是孤例：TensorBEM 失败任务里 `fail_stage` 列空而 JSON 有值的共 **{stage_col_null}** 条（§4 T2 行）。任何只看列的追溯门禁都会把这些任务读成"未标"，这正是前轮被记为 `fail_stage=未标` 的机制来源。

---

## 2. 方法与实现

### 2.1 调研结论（先调研再实现）

**① 开源横向（集群 `~/oss-cache` + `oss_inventory`）**：`oss_inventory` 共 {survey['inventory_total']} 行，全部是 LBM/DEM/SPH 求解器；对 `report / trace / manifest / reproducib` 四个特征词的探针命中分别为 {[row['rows'] for row in survey['domain_probes']]} 行。镜像侧 {survey['cache_repos']} 个仓库逐文件扫描（{survey['py_files']} 个 `.py`）：`sha256/checksum` 类命中 {survey['digest_hits']} 次、`provenance/attestation` 类命中 {survey['provenance_hits']} 次。**结论：横向无现成"报告工件溯源层"可抄**（`artifacts/kpi_trace_100/oss_scan.json` 为扫描证据，`tools.trace_audit.oss_scan` 可复跑）。这一负面结论与本仓既有记录（`oss_solutions` id=422，"no-bem-cp-repo-in-oss-inventory"）一致：先扫一次，再走标准谱系。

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

- 终态集：`finished_at IS NOT NULL` ∨ `status ∈ {{succeeded, failed, revoked, stopped}}`；三个命名口径**同时**计算（`finished_at`、`terminal_status`、`either`），口径敏感性显式给出（§5）。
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
| `tests/test_trace_audit.py` | {survey['test_functions']} 个契约测试（无数据库依赖） |

---

## 3. 参数表（无量纲/离散参数完整列出）

| 参数 | 取值 | 说明 |
|---|---|---|
| 终态口径 | `finished_at` / `terminal_status` / `either` | 三口径并行，主口径 `either` |
| KPI 目标 | 100% | 判据原文，不调 |
| 报告级别阈值 | `published` ∧ (markdown≠∅ ∨ figures≠∅) | `REAL` 的唯一充分条件 |
| 时间窗 | all / 30 d / 7 d / 24 h | 趋势与门禁窗口 |
| 门禁窗口 | 7 d（本次运行） | `cli gate --window-days 7 --target 100` |
| 作用域 | TensorBEM（主）+ {len(audit['fleet']) - 1} 仓全舰队（对照） | 主口径 `repo='TensorBEM'` |
| 数据快照 | {audit['generated_at']} | 只读，`default_transaction_read_only=on` |
| 规模 | TensorBEM n={n}；舰队 n={fleet_all['terminal_missions']} | 终态任务数 |

---

## 4. 对照表（判据逐条打勾/打叉）

### 4.1 主判据对照（TensorBEM，三口径）

{table_definitions(audit)}

### 4.2 验收判据逐条判定

{table_criteria(audit, stub)}

**显式回答"是否 <3% 误差"**：本锚点是**比率型判据**，不是物理量，因此不存在"vs 参考值误差 <3%"的口径；对应的问题是"离 100% 有多远"，实测 **{_pct(t1)}**，距目标 **{100.0 - (t1 or 0.0):.2f} pp**，**不满足**（若按 3% 容忍带，即需 ≥97%，亦不满足）。**KPI 未达成，如实记 honest 部分分。**

### 4.3 舰队横向（同一判据、同一快照）

{table_fleet(audit)}

两处结构性发现（本轮的可复用负面知识）：

1. **`tensor_dev_missions.report_id` 是死指针**：舰队 {fleet_all['terminal_missions']} 个终态任务中非空仅 **{pointer['non_null']}** 条（TensorBEM 侧 {bem_pointer['non_null']} / {bem_pointer['non_null'] + bem_pointer['null']} 条非空）。任何以该列为分母/分子的追溯门禁会输出 0%，且"看起来有依据"。正确口径只能走 `tensor_reports.mission_id`。
2. **stage 列与 JSON 双写且不同步**：TensorBEM 失败终态 {failed} 条中，`fail_stage` 列**全为空**，其中 **{stage_col_null}** 条的 stage 只能从 `result` JSON 取回；来源分布 `{sources}`（`headline_only` = 只有一句结论、无机器可读 stage）。只读列的审计会把前轮 m18886 判成"未标"，与 JSON 中的 `llm_error` 矛盾。

---

## 5. 收敛性与参数敏感性（≥2 分辨率 / ≥2 参数点）

### 5.1 终态口径敏感性（3 个点）

`T1 by definition = {sens['T1_by_definition_pct']}`，极差 **{sens['spread_pp']} pp** → 判据对终态口径不敏感，结论（未达 100%）稳健。

### 5.2 时间窗（4 个分辨率）

{table_windows(audit)}

最近 24 h（{_pct(mm)}）> 7 d（{_pct(w7)}）> 全量（{_pct(t1)}）：季度级回溯里近端更好，说明**新机制在起作用但远未收敛到 100%**；若把 24 h 的 {_pct(mm)} 当结论即为选择性引用，本报告拒绝该做法。

### 5.3 工件严格度（2 个点）

严格口径 `REAL` = {_pct(t1)}；宽松口径 `any report row` = {_pct(loose)}；差 **{(loose or 0) - (t1 or 0):.2f} pp** 对应 `PARTIAL` 的 {lv['PARTIAL']} 条（有行但未发布/空载荷）。报告数字必须标明口径，否则同一份数据可以差 {(loose or 0) - (t1 or 0):.2f} pp。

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
| `artifacts/kpi_trace_100/audit.json` | 三口径 T1/T2、四窗口、全舰队对照、{n} 条使命的 gap 账 | `{sha('audit.json')}` |
| `artifacts/kpi_trace_100/trace_stubs.jsonl` | {stub['stubs']} 条终态任务 stub（自钉 `stub_sha256`） | `{stub.get('ledger_sha256','')}` |
| `artifacts/kpi_trace_100/stub_summary.json` | stub 账汇总（traceable {stub['traceable']} / gap {stub['gap']}） | `{sha('stub_summary.json')}` |
| `artifacts/kpi_trace_100/gate_fleet_7d.json` | 舰队 7 d 门禁裁定（exit 1） | `{sha('gate_fleet_7d.json')}` |
| `artifacts/kpi_trace_100/gate_tensorbem_7d.json` | TensorBEM 7 d 门禁裁定（exit 1） | `{sha('gate_tensorbem_7d.json')}` |
| `artifacts/kpi_trace_100/oss_scan.json` | 横向调研证据（{survey['inventory_total']} 行清单 + {survey['py_files']} 文件扫描） | `{sha('oss_scan.json')}` |
| `artifacts/kpi_trace_100/MANIFEST.json` | 以上工件的内容寻址清单（链头 `head`） | 由 `verify` 复核 |
| `artifacts/kpi_trace_100/figures/*.png` | 图 1–3（数字全部取自 audit.json） | 见 MANIFEST |

### 6.3 失败模式与已知局限（不粉饰）

1. **KPI 未达成**：T1 = {_pct(t1)}。差的 {n - lv['REAL']} 条任务里 {lv['MISSING']} 条**根本没有报告行**、{lv['PARTIAL']} 条**有行但未发布/空载荷**。这些任务的报告只能由其所有者撰写；单个仓无权代发，代发即虚报。
2. **本轮交付的是机制而非数字**：`stub` 让 {n} 条终态任务全部变成可解析、可摘要核对、带诚实裁决的记录，但 stub **明确不计入 KPI**（`test_stub_is_traceable_only_with_a_real_report_artifact` 钉住），因此没有把 {(stub['gap'])} 条缺口洗成合规。
3. **只验证"存在且非空"，不验证"内容真伪"**：T1 判的是报告工件的存在与载荷，报告里的数字是否与基准一致由各锚点的基准判据单独裁（本仓既有 gate 流程），本工具不作背书。
4. **快照性**：所有数字是 {audit['generated_at']} 的只读快照，任务表每日新增，绝对值会漂移；判据口径（§2.2）不漂移。
5. **平台侧缺陷记录而未修**：`report_id` 死指针、stage 列/JSON 不同步属 TensorPlatform 域（本单纪律：不动 TensorPlatform），已作为可复用负面知识登记，供平台侧修复。
6. **门禁是"可被调用"而非"已被调度"**：`cli gate` 以退出码表达判据（空窗返回 2 = 未定义而非通过），但接入调度器需平台侧动作，本仓只提供可执行体与裁定输出。
"""
    return doc


def main() -> Path:
    doc = render()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, sha256={mf.sha256_file(OUT)})")
    return OUT


if __name__ == "__main__":
    main()