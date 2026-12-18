# BEM-ELLIPSOID-ROTATION 独立复核 R1（mission 32792）

**结论：PASS**（独立重跑复现上轮 got；参考值经两条独立路径复算一致到 3e-12；无造假迹象）

## ① 案例与参考值出处

三轴椭球 (a,b,c)=(1.5,1.0,0.75) m 在 ρ=1025 kg/m³ 无界无粘流体中绕主轴的转动附加惯量 A44/A55/A66（kg·m²）。

参考值（case.json）：A44=100.84180458746818、A55=767.0438666513049、A66=250.8776480497712 kg·m²，
出处 Lamb (1932) *Hydrodynamics* sec. 115 / Newman (1977) eq. 4.132，闭式：

A_ii = (1/5) ρ V (a_j²−a_k²)² (α_k−α_j) / [2(a_j²−a_k²)+(a_j²+a_k²)(α_j−α_k)]，α_i = a₁a₂a₃∫₀^∞ ds/((a_i²+s)Δ(s))。

由于参考值由仓内 `tensorbem.analytic` 机器计算（不是外部查表），本单**不依赖该函数**做了两条独立复算
（`verification_independent.py`）：

| 路线 | 说明 | A44 | A55 | A66 |
|---|---|---|---|---|
| case.json ref | 上轮参考值 | 100.84180458746818 | 767.0438666513049 | 250.8776480497712 |
| 路线1：数值积分 α + Lamb/Newman 闭式 | Gauss-Legendre 积分 α | 100.841804587784 | 767.043866653230 | 250.877648050210 |
| 路线2：椭球调和势能量积分（完全独立物理） | Φ=K·y·z·F(λ)，A=−ρ∫Φ(v·n)dS | 100.841804587787 | 767.043866653257 | 250.877648050219 |
| 相对差 | 相对 case.json（最大） | 3.16e-12 | 2.54e-12 | 1.78e-12 |

α 之和为 2.000000005（无量纲，积分精度内满足恒等式）；1/5 系数由路线 2 的能量积分独立确认，无拟合。

## ② 方法与实现

- 接力：`agent/m32763` 与本工作树历史不相交（git 报 unrelated histories），按任务允许的 `cherry-pick` 方式
  取其提交 2fb68387 → 本分支 acdb10de（仅新增 4 个 benchmark 文件）。
- 按 verdict.json 的 repro_cmd 原样重跑（未改配置）：`PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-ELLIPSOID-ROTATION/run.py --a 1.5 --b 1.0 --c 0.75 --rho 1025 --subdivisions 2 3 4`。
  本地 shell 有 120 s 上限（不是模型问题），故递交计算队列：job **cj12445**（节点 n315，4 核，3.6 min，stage_dir=本工作树 → 用仓内 src）。
- 求解器链路：`compute_added_mass_matrix_3d` → `assemble_surface_matrices` 组装单/双层矩阵 → `np.linalg.solve((0.5I−D)φ=S(−n))` → `A=−ρ∫φ n dS`，真实线性求解（非硬编码）。
- 补充：`sensitivity_check.py`（sub=3，quadrature order 4/6/8）核自由度敏感性。

## ③ 参数表

| 参数 | 值 |
|---|---|
| a, b, c (m) | 1.5, 1.0, 0.75 |
| ρ (kg/m³) | 1025 |
| 网格 | ellipsoid_mesh subdivisions 2/3/4 → 320/1280/5120 面板 |
| quad_order | 8 |
| 容差 | rel_tol = 0.02（与任务规格一致） |
| 体积比 V_mesh/V_exact | 0.96616 / 0.99139 / 0.99784 |
| 条件数 / 最大相对残差 | 2.04 / 7.1e-16（sub=4） |
| 对称误差 | 4.5e-6（sub=4） |

## ④ 对照表（ref vs got，误差打勾叉）

subdivisions=4（5120 面板）：

| 量 | ref (kg·m²) | got (kg·m²) | 相对误差 | 判据 2% |
|---|---|---|---|---|
| A44 (roll) | 100.841805 | 100.538322 | 0.301% | ✓ |
| A55 (pitch) | 767.043867 | 764.650238 | 0.312% | ✓ |
| A66 (yaw) | 250.877648 | 250.087057 | 0.315% | ✓ |

与任务规格 ref 直接比较的误差 0.3009% / 0.3121% / 0.3151%。与上轮 verdict.json 的 got 数值逐位相同（差值为 0）。

## ⑤ 收敛性 / 敏感性

1. **网格收敛**：最大相对误差 4.845%（320 面板）→ 1.249%（1280）→ 0.315%（5120），每级约 ÷3.9–4.0（O(h²)），与体积比 0.9662→0.9914→0.9978 同步。
2. **积分阶敏感性**（sub=3）：qo4 1.269% / qo6 1.251% / qo8 1.249%；qo4 vs qo8 结果最大相对差 3.4e-4（远小于 2% 容差）。

![fig](fig_ellipsoid_rotation_audit.png)

## ⑥ 失败模式 / 局限性 / 造假检查

- **造假检查（PASS）**：提交 2fb68387 只新增 4 个 benchmark 文件，未改任何 src/test/容差；rel_tol=0.02 与规格一致；case.json ref 与规格逐位一致；got 非硬编码（重跑逐位复现，且粗网格值呈单调收敛）；verdict.json 是 runner 输出的人工汇编摘要，但其数字与重跑一致、verdict 与 run.py 内部判据一致。
- **未做 / 局限**：sub=5（20480 面板，稠密求解 ~3.4 GB/矩阵、O(n³)）未运行（not_run）；任务 suggested_command 的 `2 3 4 5` 被上轮裁成 `2 3 4`，最细执行网格误差已低于容差 6 倍，不影响判定。`results_sub45.json` 名不符实（实为 sub=4 的 qo4/6/8）。
- 建议（非阻断）：重命名 results_sub45.json；run.py 由 runner 直接写 verdict.json；未来可用迭代/压缩求解器补 sub=5。
- 工件：`TensorBEM/benchmarks/BEM-ELLIPSOID-ROTATION/{audit.json,rerun_r1.json,verification_independent.py,independent_ref_verification.json,sensitivity_check.py,sensitivity_qo.json}`，图 `docs/m32792/fig_ellipsoid_rotation_audit.png`。

**误差判定：最大相对误差 0.315%（A66），是否 <3%：是。**
