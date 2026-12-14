# BEM-QTF-DRIFT-HIGHKA — 差频 QTF 大频差对 (ka=0.6,0.8) 细 z 梯收敛验证

**锚点** `BEM-QTF-DRIFT-HIGHKA` · **mission** m32132 · **round** 1 · **verdict** **PASS**

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：二阶波浪力里最难验证的是**差频** QTF `T(ω_i, ω_j)`（非对角）——慢漂移/系泊设计谱完全由它撑起。本单在固定底置圆柱（一阶绕射有 MacCamy-Fuchs 闭式解）上，对 **m30220 honest-FAIL 离群对** `ka=(0.6, 0.8)`（大频差 Δka=0.2，旧粗网格上非单调 22.46%→38.12%→26.61%，根因=表面 I1 梯度积项）在**更细 z 梯**（n_z≥14）上重跑，检验梯度恢复是否收敛。

**几何/参数**：深水、固定底置垂直圆柱，半径 a=1.0 m，水深 H=12/min(ka)=20 m，ρ=1025 kg/m³，g=9.80665 m/s²（标准重力，非 m30220 的 9.81）。参考=MacCamy-Fuchs 模态（m_max=14，n_theta=512 方位向积分，机器精度）。

| 参数 | 值 |
|---|---|
| 半径 a | 1.0 m |
| 水深 H | 12/min(ka) = 20.0 m |
| 密度 ρ | 1025 kg/m³ |
| 重力 g | 9.80665 m/s² |
| ka 主/次 | 0.6 / 0.8（Δka=0.2） |
| 网格梯 | (24,14) → (34,20) → (48,28)，growth=1.35 |
| 参考模态 | m_max=14, n_theta=512 |
| 容差 | 10%（rel_tol=0.1） |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**方法**：`tensorbem.qtf_drift.quadratic_qtf`（面板 BEM 差频 QTF，quadratic-pressure 部分）对每个网格级求解两个一阶绕射问题（ka=0.6、0.8），再按 `T_ij = (1/4)ρ∫_S (∇φ_i·∇φ_j*) n dS − (1/4)ρg∫_WL ζ_i ζ_j* n dl` 组装；参考=`tensorbem.cylinder_qtf.closed_form_cylinder_qtf`（MacCamy-Fuchs 闭式，机器精度）。梯度恢复用 **mls**（默认，本机 numpy 2.4.6 下 `lstsq` 正常；m30220 的 86-89% 欠估是集群 BLAS `SystemError` 的产物，非算法本征）。

**流程**：① 核参考值（`pair_integrals(0.6,0.8,g=9.80665)` 独立复算 = 5161.873811544677，与 case.json 5161.873812 一致到 8.8e-11）；② 建 `benchmarks/BEM-QTF-DRIFT-HIGHKA/`（case.json + run.py + make_figure.py）；③ 全量跑 3 级 × 2 频（**cluster_queue 递交**，cj11424，n315，40.4 min，禁指定节点）；④ 逐量对照写 results.json/verdict.json（零手抄，数字全由 run.py 程序化注入）。

**工具链**：`tensorbem.qtf_drift` + `tensorbem.cylinder_qtf` + `tensorbem.cylinder_drift.cylinder_wall_field`（MF 模态）。为支持 `--gradient mls|nodal` 交叉验证，给 `quadratic_qtf` 加了**向后兼容**的 `gradient_method` 参数（默认 mls，35 个 QTF 测试全绿）。

## 3. 计算结果（数字表，程序化注入零手抄）

**参考（闭式，g=9.80665）**：`|T_xx(ka=0.6,ka'=0.8)| = 5161.873812 N/m²`（实部 5161.487684，虚部 −63.135807）；对角 `T_xx(0.6,0.6)=4160.741485`、`T_xx(0.8,0.8)=6107.991300`；长波系数 `5π²/16 = 3.084251375340425`（Pinsky 1980）。

**BEM |T_xx| 相对误差逐级**（mls 恢复）：

| level | panels | n_θ | n_z | (0,0) ka=0.6 | (0,1) ka=(0.6,0.8) | (1,1) ka=0.8 | off-diag max |
|---|---|---|---|---|---|---|---|
| coarse | 696 | 24 | 14 | 2.58% | **0.80%** | 1.36% | 0.80% |
| medium | 1394 | 34 | 20 | 0.18% | **0.94%** | 1.70% | 0.94% |
| fine | 2736 | 48 | 28 | 0.68% | **0.05%** | 0.69% | 0.05% |

**m30220 对照**（同 (1,2) 对，nodal 恢复旧梯）：coarse(16,10)=22.46% → medium(24,14)=38.12% → r2a(32,10)=26.61%（非单调，honest-FAIL）。本单同对在 (24,14) 上 mls 仅 0.80%，fine(48,28) 收敛到 **0.05%**——细 z 梯 + mls 恢复**消除了离群**。

## 4. 结果图

- `fig_qtf_highka_convergence.png`：off-diagonal |T_xx| 误差 vs 面板数（对数轴），10% 容差线，叠加 m30220 旧梯 nodal 参考点（红色 ×）——本单（蓝）与 m30220（红）的收敛对比一目了然。
- `fig_qtf_highka_bem_vs_closed.png`：BEM |T_xx| vs 闭式 |T_xx| 散点（全部对、全部级），y=x 参考线——fine 级 (0,1) 对几乎落在线上。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **集群 `cd` 陷阱**：run_compute 的 cmd 若带 `cd /root/tp-agent/work/...` 前缀会在节点上 `Permission denied`（节点 cwd 已是 `~/jobs/<jid>/repo`，即 stage_dir 内容）；**cmd 必须不带 cd 前缀**。首投 cj11414 因此空转（rc=1），修正后 cj11424 成功。
2. **m30220 的 mls 欠估是 BLAS 假象**：m30220 报告「mls 欠估 86-89%」实为集群 `np.linalg.lstsq` 抛 `SystemError` 被防御 `except` 吞掉、`grad[i]` 留 0 的产物；本机 numpy 2.4.6 下 mls 正常，同对误差 0.05%。**负面知识需按「恢复方法+机器」重新定界**。
3. **适用范围**：本 PASS 仅对 quadratic-pressure 部分（二阶势项未实现，非对角为下界）与深水无限吃水圆柱有效；有限水深/截断圆柱/二阶势项不在本单范围。
4. **对角 (1,1) ka=0.8 误差 0.69%** 为 finest 最差项，仍 ≪10%；off-diagonal 对 (0,1)/(1,0) 对称（镜像对称性保持）。

## 6. 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准（闭式） | BEM（fine） | 相对误差 | <3%? |
|---|---|---|---|---|
| \|T_xx(0.6,0.8)\| | 5161.873812 | 5159.319088 | **0.050%** | ✅ |
| \|T_xx(0.6,0.6)\| | 4160.741485 | 4132.249485 | 0.685% | ✅ |
| \|T_xx(0.8,0.8)\| | 6107.991300 | 6150.031870 | 0.688% | ✅ |
| 长波系数 5π²/16 | 3.084251375 | — | 0.0%（闭式恒等） | ✅ |

**结论**：finest 级最差误差 0.69%688 ≪ 10% 容差，**PASS**。m30220 离群对在细 z 梯 + mls 恢复下收敛到 0.05%，梯度恢复收敛性得到验证。

**工件**：`benchmarks/BEM-QTF-DRIFT-HIGHKA/{case.json, run.py, make_figure.py, results.json, verdict.json, fig_*.png}`；复现命令 `PYTHONPATH=src python3 BEM-QTF-DRIFT-HIGHKA/run.py --levels coarse medium fine --gradient mls`。
