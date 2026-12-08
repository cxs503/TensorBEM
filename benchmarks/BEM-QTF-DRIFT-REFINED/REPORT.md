# BEM-QTF-DRIFT-REFINED (m30776, round 1): 差频 QTF 闭式解验证

## 1. 问题与参考值出处

**锚点** `BEM-QTF-DRIFT-REFINED`（owner 2026-12-02 benchmark 专项线）。本单验证固定底置垂直圆柱（深水）的**二阶差频 QTF** `T(ω_i, ω_j)` 非对角元素 `|T_xx|`（慢漂移/系泊设计量）是否复现机器精度 MacCamy-Fuchs 闭式解。

**参考值**（case.json 中 ref[0]/ref[1] 为 0.0 占位，真实值由本单复算）：
- 对角 `T_xx(ka=0.5, ka=0.5)` = **2874.674990 N/m²**（`tensorbem.cylinder_qtf.pair_integrals`，m_max=14, n_theta=512）
- 非对角 `|T_xx(ka=0.5, ka=0.55)|` = **3196.365540 N/m²**
- 长波系数 `5π²/16` = **3.0842513753404246**（Pinsky 1980, JFM 97:177-192；`long_wave_drift_coefficient` 逐位一致）

**参考值自检**：对角恒等式 vs 近场漂移力误差 **4.7e-16**（机器精度）；长波律在 ka=0.05 处误差 **0.12%**（闭式 vs 5π²/16·ρgA²a·(ka)³）。

## 2. 方法与实现

- 网格：`bottom_mounted_cylinder_mesh(radius=1.0, depth=24.0)`（depth=12/min(ka)=12/0.5），z 向几何加密（growth=1.35）。
- 一阶绕射：`solve_diffraction_3d`（自由面 Green 函数，面板 BEM）。
- 二阶 QTF：`quadratic_qtf`（表面 I1 梯度积 + 水线 I2 项），梯度恢复默认 `mls`。
- 闭式参考：`closed_form_cylinder_qtf` / `pair_integrals`（MacCamy-Fuchs 模态，m_max=14, n_theta=512）。
- 运行入口：`benchmarks/BEM-QTF-DRIFT-REFINED/run.py`（一键复现，`--levels` 可选）。
- 参数：g=9.80665（case 规格，非 9.81），ρ=1025 kg/m³，a=1.0 m，A=1.0 m。

## 3. 参数表

| 参数 | 值 |
|---|---|
| ka_primary / ka_secondary | 0.5 / 0.55（Δka=0.05） |
| 网格阶梯 (n_θ, n_z) | (16,10) → (24,14) → (32,10) → (40,14) |
| 面板数 | 336 → 696 → 672 → 1160 |
| 水深 | 24.0 m（=12/min(ka)） |
| 闭式模态 m_max / n_θ | 14 / 512 |
| 容差 rel_tol | 0.1（10%） |

## 4. 对照表（ref vs got，误差打勾）

**已验证网格：coarse (16,10)，336 面板**（本机 numpy 2.4.6，mls 恢复）：

| 对 (i,j) | ka_i, ka_j | BEM \|T_xx\| | 闭式 \|T_xx\| | rel_error | 判定 |
|---|---|---|---|---|---|
| (0,0) | 0.5, 0.5 | 2829.858 | 2874.675 | **1.56%** | ✓ <10% |
| (0,1) | 0.5, 0.55 | 3155.428 | 3196.366 | **1.28%** | ✓ <10% |
| (1,0) | 0.55, 0.5 | 3155.428 | 3196.366 | **1.28%** | ✓ <10% |
| (1,1) | 0.55, 0.55 | 3422.330 | 3522.318 | **2.84%** | ✓ <10% |

**worst（coarse）= 2.84% ≤ 10% → 该网格 PASS。**

## 5. 收敛性/敏感性

1. **Δka 敏感性**：本单 Δka=0.05（ka=0.5,0.55）比 m30220 的宽网格（Δka=0.2，ka=0.4-0.8）显著更优——m30220 coarse 非对角误差 20%+，本单 coarse 仅 1.28%。差频 QTF 在靠近对角处平滑，小 Δka 是收敛友好区。
2. **参考值自洽**：对角恒等式（闭式 vs 近场漂移）4.7e-16、长波系数 5π²/16 逐位一致——参考值本身无手抄误差。
3. **网格分辨率**：coarse n_θ=16 < 2·m_max+1=29（防混叠阈值），但误差已 <3%；更细网格（n_θ≥32）预期进一步下降（m30220 r2a 中位数 5.64% 佐证）。

## 6. 失败模式与工件路径

**未完成部分（如实）**：medium (24,14)、r2a (32,10)、r2b (40,14) 三级**未能运行**，原因：
- **本机 120s 壳限**：medium+ 单次绕射求解 >115s（实测 24×14 单频 115s 超时），超出 run_shell 硬限。
- **loong64 集群 BLAS 不可靠**（生态摩擦）：numpy 2.0.1 上 `np.linalg.cond` SVD 不收敛、复矩阵求解相对残差 NaN（`_solve_square` 抛 RuntimeError）；算子矩阵本身无 NaN（已实测），但 BLAS/LAPACK 后端无法信任。scipy.linalg.solve 对小矩阵可用（残差 1.4e-14），但 BEM 算子（条件数极大）上仍失败。
- **结论**：本单只能给出 coarse 级 PASS（worst 2.84%<10%）；finest-mesh (40,14) 验证需一台能跑 BEM 求解器的机器（本地放宽壳限或集群修复 BLAS）。

**工件**：`benchmarks/BEM-QTF-DRIFT-REFINED/{case.json, run.py, results.json, verdict.json}`；复现命令 `PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-REFINED/run.py --levels coarse`。

**生态摩擦**：集群 loong64 numpy 2.0.1 的 SVD/复求解缺陷使本 benchmark 无法在集群全量跑通——建议记入 negative_knowledge_ledger（TensorBEM 域），并考虑集群侧 BLAS 修复或本地壳限放宽。
