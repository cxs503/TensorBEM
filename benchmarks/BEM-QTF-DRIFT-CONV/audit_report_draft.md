# 独立复核 R1 · BEM-QTF-DRIFT-CONV（m31612 审计 m31567）

**锚点** `BEM-QTF-DRIFT-CONV`（owner 2026-12-02 benchmark 专项线）。本单为独立复核官，不信任上轮 m31567 的 PASS 报告，独立重跑并核验。

## 1. 问题与 ref 出处

**物理问题**：固定底置垂直圆柱（深水，a=1.0 m，ρ=1025，g=9.80665）的二阶**差频** QTF `T(ω_i,ω_j)` 非对角元素 `|T_xx(ka=0.5, ka'=0.55)|`（慢漂移/系泊设计量）是否复现机器精度 MacCamy-Fuchs 闭式解，并给出网格收敛性证据。

**ref 出处（独立核验）**：
- `|T_xx(0.5,0.55)|` = **3196.365539995406 N/m²**：`tensorbem.cylinder_qtf.pair_integrals`（MacCamy-Fuchs 模态，m_max=14, n_theta=512）。**独立复核**：用 scipy.special（jv/jvp/hankel1/h1vp）重建 MF 模态（不 import `tensorbem.cylinder_drift`），与 `pair_integrals` 逐位一致（rel diff 1.4e-16 real / 7.7e-15 imag）。
- 长波系数 `5π²/16` = **3.0842513753404246**：`long_wave_drift_coefficient()` 逐位一致；m17263 审计独立复算（ka=1e-4 → 3.0842513989，rel 7.65e-9）。
- 对角恒等式：闭式 vs 近场漂移 4.7e-16（机器精度），vs Maruo 远场 0.0。

## 2. 方法与实现（独立重跑）

- 接力合并 `agent/m31567`（fast-forward，10 个 benchmark 文件）。
- 按 `verdict.json` 的 `repro_cmd` 重跑：`PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-CONV/run.py --levels coarse medium fine ultra`（配置不改动）。
- 重跑递交集群 cj10431（n315，8 核，stage_dir=本工作树），与 m31567 原跑（cj10396，n330）不同节点——独立于原跑环境。
- 参考值独立复算（scipy 重建 + 仓内模块双路）；测试 `test_cylinder_qtf.py` 19 passed、`test_qtf_drift.py` 16 passed。

## 3. 参数表

| 量 | 值 | 说明 |
|---|---|---|
| ρ | 1025 kg/m³ | 海水密度 |
| g | 9.80665 m/s² | 重力加速度（case 规格） |
| a | 1.0 m | 圆柱半径 |
| ka_primary / ka_secondary | 0.5 / 0.55 | Δka=0.05（小频差） |
| 网格梯级 | (16,10)→(24,14)→(34,20)→(48,28) | θ×z，z 向 growth=1.35 |
| 面板数 | 336→696→1394→2736 | |
| 闭式 m_max / n_θ | 14 / 512 | 机器精度 |
| 容差 rel_tol | 0.08（8%） | 最细网格级判定 |

## 4. 对照表（待重跑结果回填）

| 级 | (i,j) | BEM \|T_xx\| | 闭式 \|T_xx\| | rel_error | <8% |
|---|---|---|---|---|---|
| （重跑结果待 cj10431 完成后回填） | | | | | |

## 5. 收敛性/敏感性（至少两点）

1. **小频差（Δka=0.05）收敛**：m31567 原跑 coarse 2.84% → medium 1.47% → fine 0.46% → ultra 0.83%，全部 <8%。与 m30833 审计（m30776）的 coarse/medium 独立重跑值逐位一致。
2. **大频差（Δka=0.2/0.4）已知缺陷**：m17277 审计（ka=0.4/0.6/0.8）发现非对角误差 20-32% 且不随加密下降；m30220（qtf_drift_round2）定位根因为表面 I1 梯度恢复（mls）在大频差对上的 73% 误差。**本案例（小频差）不触及该缺陷**——PASS 仅对 Δka=0.05 有效，大频差 regime 是已知负面知识（不因本 PASS 而消除）。

## 6. 失败模式与工件路径

- 失败模式：若重跑结果与 m31567 原跑不一致（>1e-6 量级）或 ultra 级误差 >8%，则 FAIL。
- 工件：`benchmarks/BEM-QTF-DRIFT-CONV/{case.json, run.py, results.json, verdict.json, audit.json, fig_*.png}`。
- 生态摩擦：首次递交（cj10428）因 GitHub 克隆网络故障失败（stage_dir 缺省），改用 stage_dir 后成功（cj10431）；重跑结果在节点 /tmp，需从 job 日志/回传提取。

**状态**：audit.json 已落盘（ref_check/tamper_check 完成，verdict=PENDING_RERUN）；重跑 cj10431 运行中（~20 min / 预计 55 min）。
