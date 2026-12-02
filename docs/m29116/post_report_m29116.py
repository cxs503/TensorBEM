import os, json, base64, urllib.request

base = os.environ['TENSOR_API_BASE']
tok = open('/tmp/tok.txt').read().strip()
png = base64.b64encode(open('/root/tp-agent/work/m29116/docs/m29116/fig1_t1_controlled_experiment.png', 'rb').read()).decode()

md = """## ① 案例介绍

交差核验单（非重做）：对象 m18936（KPI-TRACE-100·谱系追溯 100%·TensorBEM，succeeded/accepted）。物理背景=平台任务谱系可追溯性 KPI：终态任务 100% 有 published 报告工件可溯。参数：TensorBEM 终态任务 904 条（2026-11-13 快照）/ 1492 条（2026-12-02 复算）；判据=feature_ledger acceptance 原文「终态任务 100% 有报告工件可溯」。

## ② 怎么做的

独立取证（分支 agent/m18936 三 commits a3641f6f/1913d30b/4a1e9b49 检出复跑）+ 独立复算（审计方自写 SQL 与 Python，不复用被审代码）+ 受控实验（同一冻结任务集三路径对照）。工具链：psql（foundation 只读）/ pytest / python -m tools.trace_audit.cli。

## ③ 计算结果（程序化注入，零手抄）

### 验收三件套

| 项 | 核验结果 |
|---|---|
| run_artifacts | 10 工件在分支工件目录（kpi_trace_100）；cli verify 复跑 ok=true checked=10 findings=[] |
| benchmark ref vs got | tensor_benchmark_cases anchor_slug=KPI-TRACE-100 → 0 行（全表 169 行）；KPI 目标 100% 出自 feature_ledger；实测 T1=57.52%（快照）/ 54.36%（独立 SQL）→ KPI 未达成，honest 部分分成立 |
| repro_cmd | 复跑一致：audit 可重跑、verify ok、gate 退出码 1（破线）/ 空窗 2（未定义） |

报告六段（tensor_reports id=17537，published，3 图）齐全；报告数字与提交快照 audit.json 逐项一致（57.5221/63.8274/61.5942/gap 392/fail_stage 来源 43+10+85）。

### 受控实验（同一冻结任务集，TensorBEM terminal=1492，2026-12-02）

| 路径 | terminal | REAL | T1 |
|---|---|---|---|
| 被审工具 DB 模式 | 1492 | 715 | 47.9223% |
| 被审工具 离线 JSON 模式 | 1492 | 811 | 54.3566% |
| 审计方独立 SQL | 1492 | 811 | 54.3566% |

## ④ 结果图

![fig1](fig1_t1_controlled_experiment.png)

图1 受控实验：DB 适配器列别名缺陷（db.py:22 has_markdown vs coverage.py:112 markdown）致 markdown-only 报告误判 PARTIAL，T1 低估 6.43pp（96 条）。

## ⑤ 注意点

1) 缺陷方向保守（低估），KPI 未达成结论与 gate 红判不受影响，无虚报放大；2) 16 个契约测试全过但未钉适配器契约（tests 直接构造 markdown 键 dict，绕过 db.py）；3) 分支未并入 main（3 commits 悬置，git 对象完好）；4) 锚点无 benchmark case（0 行）→ 无 ref/tolerance 裁判行，L4 不可判（与前单 m15177 verdict id=249 同口径）；5) 快照数字随库漂移（904→1492 终态），判据口径不漂移。

## ⑥ 误差判定

本锚点为比率型判据（KPI 目标 100%，非物理量），无文献 ref；「是否<3%」对应问题=离 100% 距离：实测 54.36%（独立 SQL 复算）/ 57.52%（交付快照），距目标 45.64pp / 42.48pp，**不满足**，honest 部分分如实成立。交付 headline 57.52% 与独立复算 54.36% 差 3.16pp（快照期 vs 当前期 + D1 缺陷叠加），已逐项归因，不粉饰。

**判级 L2**（独立功能实现：真代码 输入→计算→输出 + 16 测试 + 工件可复现；非 L3 无平台集成调用方；非 L4 无基准 case + KPI 未达成 + 主模式测量缺陷）。verdict 已落表 id=964（repo=TensorBEM, scope=m18936 KPI-TRACE-100, mission_id=29116, level=2, verdict_by=board-audit, gate_state=pending 待 maturity_gate 机器复核）。
"""

payload = {
    'title': 'KPI-TRACE-100 交差审计（m18936）：verdict L2 落表 id=964 + 独立复算揪出 DB 适配器列别名缺陷（T1 低估 6.43pp）',
    'summary': '交差核验 m18936：三件套在位（10 工件 verify ok / 16 测试复跑全过 / repro_cmd 复跑一致）；独立 SQL 复算 811/1492=54.36% vs 交付 57.52%（快照）——受控实验定位 db.py:22 列别名 bug（has_markdown vs markdown），markdown-only 报告误判 PARTIAL，T1 系统性低估 6.43pp（96 条），方向保守不改变 KPI 未达成结论；锚点无 benchmark case（0 行）L4 不可判；判级 L2，verdict id=964 落表待 gate 复核。',
    'scenario_key': 'board-audit',
    'mission_id': 29116,
    'tags': ['board-audit', 'KPI-TRACE-100', 'TensorBEM', 'm18936', 'maturity-verdict'],
    'markdown': md,
    'figures': [{'name': 'fig1_t1_controlled_experiment.png',
                 'caption': '受控实验：同一冻结任务集三路径 T1 对照（DB 模式 47.92% vs 离线 JSON 54.36% vs 独立 SQL 54.36%），DB 适配器列别名缺陷致低估 6.43pp',
                 'png_base64': png}],
}
req = urllib.request.Request(base + '/tensor/reports', data=json.dumps(payload).encode(),
                             headers={'Authorization': 'Bearer ' + tok, 'Content-Type': 'application/json'})
r = urllib.request.urlopen(req, timeout=60)
d = json.loads(r.read())
print('report posted id=', d.get('id'), 'status=', d.get('status'))
