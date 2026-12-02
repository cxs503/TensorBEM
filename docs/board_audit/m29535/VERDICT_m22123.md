# 交差核验 VERDICT — m22123（H6-MATURITY-GATE · TensorBEM）

- 核验席位：board-audit **m29535**（本单，非重做）
- 被审单：**m22123**（锚点 H6-MATURITY-GATE，repo=TensorBEM，status=succeeded，
  finished 2026-11-15T16:38:15Z；PR #1048 merged（merge commit `4ec6b004`），
  后由 #1205 二次合并 `692f4d2d`/`e316ebce`（空合并，无文件变更））
- 唯一裁判：`tensor_benchmark_cases` id=12（anchor_slug='H6-MATURITY-GATE'）：
  metric=`门禁覆盖率=可失败门/产出线`，tolerance=`=100%`，status=**pending**
- 审计工作树：`agent/m29535` head=`bddc6d09`（origin/main 基线，含 m22123 全部交付）
- 被审 worktree `/root/tp-agent/work/m22123` 已回收 → 全部证据从 merged main 复核（F5）

## ① 交付物取证（三件套）

| 核验项 | 结论 | 关键数字 |
|---|---|---|
| A1 impl_files 存在+非占位 | ✅ | `src/tensorbem/maturity_gate.py` 649 行（L0-L5 阶梯/门禁覆盖率/交叉一致性/报告生成），`impl_real` 判据过（主体>40 行、placeholder<3） |
| A2 entry 可执行 | ✅ | `PYTHONPATH=src python3 -m tensorbem.maturity_gate` rc=0；`--json`/`--report` 三形态均出数 |
| A3 run_artifacts | ⚠️→✅ | **m22123 未交付任何运行工件**（changed_files 仅 src+tests+docs 3 件）；审计独立重跑生成 4 件（`runs/m29535_audit/`），双跑 sha256 逐位一致 `e004e2d2…`（确定性成立） |
| A4 tests | ✅ | `pytest tests/test_maturity_gate.py`：**24 passed**（审计复跑 74.75s）；24 例为不变量测试（49 处 assert：阶梯蕴含关系/覆盖率计数闭合/交叉一致性对称/CLI 行为），非空转 |
| A5 基准裁判（唯一裁判） | ✅ | 注册 case id=12：ref=100%（tolerance =100%）；审计独立重跑 got=**100.0%**（82/82 failable 全过）；两种口径（可失败门/产出线、passing/failable）均 100.0% → **容差内，误差 0.0pp** |
| A6 repro_cmd | ✅ | `PYTHONPATH=src python3 -m tensorbem.maturity_gate --json <out>` 审计执行 rc=0，双跑 bit-identical |
| A7 报告六段 | ❌ | **平台报告缺失**：`tensor_reports` 0 行（mission report_id=NULL，report_owed=true）；仓内 `docs/maturity_gate_report.md`（139 行）是工具生成工件（5 节），非六要素论文级报告 → 报告欠账（平台已挂账），不改变功能级别 |

## ② 判级（L0-L5，级别=功能实质）

| 级 | 判据 | 结论 |
|---|---|---|
| L2 独立功能实现 | 真代码 输入→计算→输出 | ✅ 输入=capability_evidence 注册表 82 行；计算=成熟度推导+门禁+交叉一致性（20 对 0 不一致）；输出=表/JSON/报告 |
| L3 系统集成 | 主求解器/平台侧真调用 | ❌ `grep -rn maturity_gate src/` 除模块自身 0 命中；无 CI workflow、无 benchmark driver、无平台调用方（与先例 m15050 同形，该单 board-audit m15219 判 L2，verdict id=248） |
| L4 基准验证 | 完整算例+误差分析+可复现 | ❌ L3 前置不达；注册基准虽达标（100.0%=100%）但为**自指口径**（门量自己的注册表健康度），且 73 个 L3/L4 标签为关键词启发式（F1），无独立参考 |
| L5 科研工程 | 外部锚点 | ❌ 无文献/实验锚 |

**裁定 = L2**（L2 消账；L3/L4/L5 明确不达，差异已写明）。

## ③ 发现（按严重度）

1. **F1（中）关键词启发式判级**：`_detect_*`（maturity_gate.py:103-238）对测试文件做
   regex/关键词匹配（"exact"/"capytaine"/"convergence"…），测试文件仅提及即升级。
   100% 覆盖率数字真实可复现，但 47×L3/26×L4 的逐能力标签是启发式而非语义核验。
   与先例 F1（m15219 对 m15050 的 verify 过宽声明）同类。
2. **F2（中）gate_pass 对 REAL 行无条件 True**（grade_maturity，maturity_gate.py:316-318）：
   门只对 WITHHELD/STALE 行失败，不重跑能力测试 → "100% 覆盖" = "无 stale/withheld 证据行"，
   非 "82 项能力此刻全部复验通过"。
3. **F3（低）平台报告缺失**（report_owed=true）；仓内 doc 为生成工件 5 节，非六要素。
4. **F4（信息）口径细微差**：注册 metric「可失败门/产出线」vs 工具公式「passing/failable」；
   当前 82 行注册表下两者均 100.0%（全行可失败、全门过），基准裁判两种读法都过。
5. **F5（信息）被审 worktree 已回收**：证据全部改从 merged main（4ec6b004）复核，无溯源断链。
6. **F6（中）已提交报告相对当前 main 已陈旧**：`docs/maturity_gate_report.md` 声明分布 L1:0/L5:1，
   审计重跑 L1:1/L5:0（注册表交付后演化：`conditioning` 现为 MOCK/L1，原 L5 行不再 L5）；
   覆盖率仍 100.0%（82/82），基准裁定不变，但已提交表格与当前树不符（审计执行 entry 默认形态时
   现场复现该漂移，已 revert 被审文件，最小改动）。

## ④ 未核查（unknown，不记为通过）

- 集群 loong64 复跑（毫秒级任务，本地复跑足够，同先例 m15219 口径）
- 73 个 L3/L4 标签的逐能力语义核验（超出交差核验范围，已列 F1）
- CI x86 复现

## ⑤ 落表

`tensor_maturity_verdicts`（repo=TensorBEM, scope='m22123 H6-MATURITY-GATE',
mission_id=29535, level=2, verdict_by=board-audit）——evidence 键=真实指针，
待 maturity_gate 守护机器复核（gate_level≥2 → confirmed 消账）。
