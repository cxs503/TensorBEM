# m29240 · 交差审计 m22590（GAP-ICE-GATE-POWER · TensorBEM）

**对象** m22590（succeeded，PR #1093 已并；交付物经 3af980b9 入 origin/main）
**verdict** id=1016（tensor_maturity_verdicts，board-audit，level=4，gate_state=pending）
**报告** tensor_reports id=26592（六要素齐全，2 图内嵌）

## 三件套核验结论

| 件 | 结论 | 证据 |
|---|---|---|
| run_artifacts | ✅ 真存在 | results.json（367 行）/ docs×2 / fig（1950×546 PNG）均在 origin/main（3af980b9） |
| 基准 ref vs got | ✅ 在容差内（判决目标除外，如实标 no） | 闭合解 4.97e-6 / 3.75e-4 / 4.97e-6；A_inf=225.35 t/m vs #19234 228.6 t/m → +1.44 % <3 %；vs 链声明 86.1 t/m → −61.79 %（判决目标） |
| repro_cmd | ✅ 可执行，机器精度复现 | pytest 6/6（26.70 s）；repro 驱动再生工件，231 数值叶最大相对差 1.366e-12，零结构差异 |

## 判级 L4（完整算例 + 误差分析 + 可复现）

- 完整算例：B=20 m / T=6 m / ρ=1025 剖面，两支谱极限（A_inf 与刚性壁支，后者净通量 40 m≠0 被显式判不可容许）。
- 误差分析：观测阶 p=1.254、最细对变化 0.266 %、Richardson 极限、信息量（3 % 门最小可检缺陷 2 %）、5 负控 4 拒 1 如实未拒。
- 可复现：审计员独立重跑测试与驱动，机器精度一致；闭合解 exact 字段审计员独立重算逐位一致。
- 与 FEM 路线（verdict 901，L2）差异：BEM 路线裁判为外部（闭合解精确基线 + 独立锚 #19234），FEM 路线 ref 仅自算路线均值（自指）。
- L5 未达：无工程闭环、无实验/文献外部参考（文献锚为两路线共同缺口）。

## 缺口（非阻断）

- **F1**：`tensor_benchmark_cases` 无 `GAP-ICE-GATE-POWER` 行（0 行）→ 需补注册（ref=225.35 t/m，tol 3 %）。
- **F2**：cluster_jobs id=4244 状态列 succeeded/rc=0 与日志 rc=1（Permission denied）矛盾 → 128 面板/侧全阶梯点未算出；工件 not_run 披露准确；需修集群状态记账。
- **F3**：MC 检出概率 0.17 仅 6 抽（弱统计量，已标注）。
- **F4**：mission 行 server_quality_audit gate_valid=false（auto-approve 路径，本审计即独立裁判）。

## 审计员独立性限制

- m22590 工作树已不在盘上，核验针对已并 main 状态（3af980b9）。
- 独立锚 #19234 为生态内部（另一 mission 报告），非文献/实验值；无外网。
- 闭合解基线由审计员从第一性原理重算，与工件逐位一致。

## 产物

- `verdict_evidence.json`（落表 evidence 原件）
- `make_audit_figures.py` / `post_audit_report.py`（图与报告生成器，数字全部程序化注入自 results.json）
- `audit_fig1_ladder_baselines_controls.png` / `audit_fig2_informativeness_adjudication.png`
