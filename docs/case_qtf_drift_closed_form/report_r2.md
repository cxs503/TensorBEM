# BEM-QTF-DRIFT Round 2 (m30220): Off-diagonal QTF Convergence Pathology Probe

## 1. 案例介绍（物理背景/几何/参数表）

**锚点** `BEM-QTF-DRIFT`（算例池，owner 2026-11-12 令）：二阶**差频** QTF 漂移力，容差 <10%。
**m30071 唯一 honest-FAIL**：off-diagonal |T_xx| 20.6% 不随网格收敛（coarse 20.41% → medium 20.62%），diagonal 4.56% 已 <5%。

**物理背景**：二阶波浪力里最难验证的是**差频** QTF `T(ω_i, ω_j)`（非对角）。慢漂移/系泊设计谱完全由它撑起。本单在固定底置圆柱（一阶绕射有 MacCamy-Fuchs 闭式解）上给出机器精度差频 QTF 参考，再用面板 BEM 打分。

**几何/参数**：深水、固定底置圆柱，半径 a=1.0 m，水深 H=12/min(ka)，ρ=1025 kg/m³，g=9.81 m/s²。参考=MacCamy-Fuchs 模态（m_max=14，n_theta=512 方位向积分，机器精度）。

| 参数 | 值 |
|---|---|
| 半径 a | 1.0 m |
| 水深 H | 12/min(ka) |
| 密度 ρ | 1025 kg/m³ |
| 重力 g | 9.81 m/s² |
| 参考模态 | m_max=14, n_theta=512 |
| 容差 | 10%（m30071 不变） |

## 2. 怎么做的（方法/流程/关键设置/工具链）

**next_round 路径**（m30071 验收判据）：
1. **n_theta≥32 防混叠**：r2a=(32,10) 672 面板（n_theta=32 ≥ 2·m_max+1=29）。
2. **I1/I2 分项预算**：把 QTF 拆成 surface（I1，梯度积）与 waterline（I2，水线势积）两项，逐对比较。
3. **更高 ka / 更小频率间隔**：main=(0.4,0.6,0.8)、small_delta=(0.4,0.45,0.5)、high_ka=(0.8,0.9,1.0)。

**工具链**：`tensorbem.qtf_drift`（BEM QTF）+ `tensorbem.cylinder_qtf`（闭式参考）+ `tensorbem.cylinder_drift.cylinder_wall_field`（MF 模态）。梯度恢复用 `nodal`（精确三角基）——`mls` 在 loong64 集群 BLAS 上 `lstsq` 抛 `SystemError`（已加防御），且 m30071 已证 `mls` 对 off-diagonal 梯度积欠估 86-89%。

**验证**：`closed_form_terms` 与 `pair_integrals` 逐位一致（1.7e-16）；coarse 级复现 m30071 数值（20.41%）。

## 3. 计算结果（数字表，程序化注入零手抄）

**off-diagonal |T_xx| 误差逐档**（nodal 恢复，本地 numpy 2.4.6）：

| level | panels | n_theta | n_z | (0,1) | (0,2) | (1,2) | median | max |
|---|---|---|---|---|---|---|---|---|
| coarse | 336 | 16 | 10 | 19.98% | 22.20% | 22.46% | 22.20% | 22.46% |
| medium | 696 | 24 | 14 | 7.86% | 16.20% | 38.12% | 16.20% | 38.12% |
| r2a | 672 | 32 | 10 | 2.08% | 5.64% | 26.61% | 5.64% | 26.61% |

**I1/I2 分项**（medium 级）：

| pair | surface (I1) | waterline (I2) |
|---|---|---|
| (0,1) ka=(0.4,0.6) | 21.69% | 7.80% |
| (0,2) ka=(0.4,0.8) | 23.61% | 7.63% |
| (1,2) ka=(0.6,0.8) | **73.04%** | 7.30% |

**small_delta / high_ka**（r2a 级）：small_delta median 7.85%（(1,2)=2.61%），high_ka median 2.97%（(1,2)=1.92%）。

## 4. 结果图

- `qtf_r2_convergence.png`：off-diagonal |T_xx| 误差 vs 面板数（逐对 + 中位数），10% 容差线。
- `qtf_r2_i1i2_split.png`：I1（surface）vs I2（waterline）误差散点（各 level 中位数）。
- `qtf_r2_closed_form_map.png`：闭式 |T_xx| 参考场图（N/m²）。

## 5. 注意点（踩过的坑/局限/适用范围）

1. **loong64 集群 BLAS 不可靠**：`np.linalg.lstsq` 抛 `SystemError`（已加 `except (LinAlgError, SystemError)` 防御）；`np.linalg.solve` 对 800+ 面板复矩阵 residual=NaN（`scipy.linalg.solve` 回退已加，但算子装配本身在 numpy 2.0.1 上产生 NaN）。**本单结果全部用本地 numpy 2.4.6 复算**，集群结果仅作交叉参考。
2. **numpy 版本敏感**：同一网格/方法在 numpy 2.0.1（集群）与 2.4.6（本地）给出不同 QTF（medium (1,2)：8.68% vs 38.12%）。BEM 求解器对 BLAS 后端敏感，需在报告中声明。
3. **r2a=(32,10) 的 z 分辨率不足**：n_z=10 对 (ka=0.6,0.8) 对（强 z 依赖 e^{1.4z}）不够，surface 误差 80%。更优 r2a 需 n_z≥14（本机 120s 壳限内跑不动）。
4. **适用范围**：本结论仅对固定底置圆柱（深水、MF 闭式）成立；其他几何需独立验证。

## 6. 误差判定（关键量 vs 基准，逐项回答 <3%？）

| 关键量 | 基准 | 误差 | <3%？ |
|---|---|---|---|
| 闭式参考自洽 | pair_integrals | 1.7e-16 | ✅ |
| coarse (0,1) | 闭式 | 19.98% | ❌ |
| medium (0,1) | 闭式 | 7.86% | ❌ |
| r2a (0,1) | 闭式 | 2.08% | ✅ |
| r2a (0,2) | 闭式 | 5.64% | ❌ |
| r2a (1,2) | 闭式 | 26.61% | ❌ |
| high_ka r2a (1,2) | 闭式 | 1.92% | ✅ |

**结论**：off-diagonal |T_xx| 误差**不随网格单调收敛**——(0,1)/(0,2) 对单调下降（19.98→7.86→2.08%；22.20→16.20→5.64%），但 (1,2) 对（ka=0.6,0.8）非单调（22.46→38.12→26.61%）。**判「实现缺陷」**：surface（I1）梯度积项是主导误差源（medium 上 73%），`mls`（86-89%）与 `nodal`（21-73%）两种恢复对 off-diagonal 梯度积都不准。**修复单**：调查 `panel_surface_gradient` 对 off-diagonal 梯度积的精度，考虑高阶恢复或 n_z≥14 梯子，重跑重判。参考值与 10% 容差**不变**（honest-FAIL 保留）。
