# BEM-TANK-FREE-SURFACE-CORRECTION — 基准验证报告 (m33675, round 1)

**Verdict: PASS** — 全部 4 个关键量与闭式 slack-tank 自由液面修正一致，最大相对误差 0.000e+00 ≤ rel_tol 1e-06。

## ① 案例介绍

- **物理背景**：船舶携带部分装载液舱时，舱内液面保持水平，重心随船体横摇/纵摇在船体坐标系内滑动，导致复原力矩下降（自由液面修正 FSC）。
- **船体/液舱参数**：L=50.0 m, B=12.0 m, T=3.0 m, 排水体积 ∇=1800.0 m³（Cb=1.0，矩形驳船几何自洽）；液舱自由液面 10.0 m × 6.0 m，液体密度 ρ_l=1000.0 kg/m³，海水密度 ρ_w=1025.0 kg/m³，g=9.80665 m/s²。
- **参考公式与出处**：dGM_T=ρ_l I_xx/(ρ_w ∇), dGM_L=ρ_l I_yy/(ρ_w ∇), dC44=−ρ_l g I_xx, dC55=−ρ_l g I_yy，I_xx=l·b³/12=180 m⁴, I_yy=b·l³/12=500 m⁴（Biran & Pulido, *Ship Hydrostatics and Stability* 2nd ed. 2014; IMO IS Code 2008）。参考值已按闭式独立复算，与原设计值一致（无需修正）。

## ② 方法与实现

- 复用仓内能力 `tensorbem.tank_free_surface`（不另起炉灶）：
  - 主路线：`TankFreeSurface.from_polygon` — Green 公式精确多边形扇积分得到质心二阶矩，再 `free_surface_correction(...)` 构造 6×6 复原矩阵修正。
  - 交叉核验：`rectangular_free_surface` 闭式构造；质心平移不变性；Gauss–Legendre 24×24 求积液面势能 Hessian（ρ_l g/2 ∫(yφ−xθ)² dA）；将修正施加到 50×12×3 矩形驳船完整复原矩阵。
- 产物：`benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/`（case.json / run.py / results.json / verdict.json / make_figures.py / figures/comparison.png）。

## ③ 参数与计算结果表

| 量 | 闭式参考 ref | TensorBEM got | 相对误差 | 判定 (≤1e-6) |
|---|---:|---:|---:|:---:|
| dGM_T [m] | 0.097560975610 | 0.097560975610 | 0.00e+00 | ✓ |
| dGM_L [m] | 0.271002710027 | 0.271002710027 | 0.00e+00 | ✓ |
| dC44 [N·m/rad] | -1765197.0 | -1765197.0 | 0.00e+00 | ✓ |
| dC55 [N·m/rad] | -4903325.0 | -4903325.0 | 0.00e+00 | ✓ |

液舱自由液面矩：I_xx=180.0 m⁴, I_yy=500.0 m⁴, I_xy=0.0 m⁴, Area=60.0 m²。

## ④ 结果图

![comparison](figures/comparison.png)

（左）GM 减小量 ref vs got；（中）复原矩阵修正 dC44/dC55；（右）驳船完整 vs 含液舱 GM（完整 GM_T=3.000 m → 含液舱 2.9024 m）。

## ⑤ 注意点 / 收敛性与敏感性

- **双路线一致**：多边形精确积分与闭式构造的 I_xx/I_yy/dGM 相对差 0.00e+00（机器精度）。
- **平移不变性**：液舱质心移至 (12.5, −3) 后 I_xx/I_yy 相对差 0.00e+00。
- **独立能量路线**：Gauss–Legendre 势能 Hessian 与 dC44/dC55 相对差 2.24e-15 / 2.28e-15。
- **物理可容许性**：修正矩阵 roll/pitch 块特征值 [-4903325.0, -1765197.0] 均 ≤0（自由液面只减小复原刚度），heave 修正 0.0（不增加垂荡复原），off-diagonal dC34=0.0（矩形对称液舱应为 0）。
- **局限性**：本案例为纯代数/精确矩积分（不是波动 BEM 求解），验证的是静水自由液面修正能力；未涉及液舱晃荡动力耦合。

## ⑥ 误差判定

- 逐项相对误差：dGM_T 0.00e+00，dGM_L 0.00e+00，dC44 0.00e+00，dC55 0.00e+00，最差 0.00e+00。
- **是否 <3%**：是（远小于 3%，且满足本案例 rel_tol=1e-6 门限）。
- 复现命令：`PYTHONPATH=src python3 benchmarks/BEM-TANK-FREE-SURFACE-CORRECTION/run.py --length 10 --breadth 6 --volume 1800`（本地 <1 s，无需集群）。
