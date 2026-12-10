# M108.1 TensorBEM 辐射/附加质量能力首验 — Hulme 浮半球辐射（A11/A33 vs Hulme 1982 多极展开）

*锚点*：`BEM-HULME-HEMISPHERE-LOWKA` · *mission*：31302 · *仓库*：TensorBEM ·
*分支*：`agent/m31302` · *生成时间*：2026-12-10T16:39:45Z

**Headline: PASS** — TensorBEM 浮半球辐射 A11/A33 vs Hulme (1982) 多极级数，ka∈[0.05, 0.1, 0.2, 0.5]，最差 |rel err| = 0.464 %（门 5.000 %；全部 8 个关键量 < 3 %）

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景.** 半径 a = 1.0 m 的半球浮体（平直面与静水面齐平、深水）受迫在
纵荡 (surge, A11) 与垂荡 (heave, A33) 方向作简谐运动。附加质量以 `A/(ρ·∇)` 无量纲化，
`∇ = 2πa³/3 = 2.094395 m³` 是**精确**排水体积（不是网格体积）。

**基准.** Hulme (1982), *J. Fluid Mech.* **121**:443–463, 球谐波自由多极展开（wave-free
multipole expansion）。本仓把该**方法**重新推导为 `tensorbem.analytic.hulme_hemisphere_radiation`
并于运行时求值（不转录任何印刷数字；付费墙下无原文可抄）。

| 参数 | 值 |
|---|---|
| 半径 a | 1.0 m |
| 密度 ρ | 1025.0 kg/m³ |
| 重力 g | 9.80665 m/s² |
| 精确排水体积 ∇ | 2.094395 m³ |
| ka 网格 | [0.05, 0.1, 0.2, 0.5] |
| 网格 | 内接正多面体常面元，1024 面元（subdivisions=4）；对照 256 面元 |
| 参考截断 | 144 项，求积阶 288（阶梯 [48, 96, 144, 192]） |
| 容差 | rel_tol = 0.05（5.000 %） |
| 求解器 | `tensorbem.free_surface_solver3d.solve_radiation_3d`（Kelvin/Havelock Green 函数常面元 BIE + 内部 CHIEF 空场方程） |

**本单要回答的问题.** TensorBEM 的辐射/附加质量能力，在浮半球低 ka 段能否与 Hulme (1982)
多极级数在 5.000 % 内一致？

**首验发现的背景.** 锚点 `BEM-HULME-HEMISPHERE-LOWKA` 的既有判定（mission 30601，PASS）来自一个
**错频率**的求解：驱动把 `nu = ka²` 传给 `solve_radiation_3d`，而该参数是波数
`k`（求解器内部 `ω = √(g·ν)`，深水色散 `ω² = g k` ⇒ `ν = k = ka/a`）。于是旧结果是在
`k = ka²` 处算出来的（ka=0.05 处小了 20 倍），却与 `ka` 处的参考比较。mission 31302 修好驱动后重跑本表。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

| # | 步骤 |
|---|---|
| 1 | 读任务与既有工件：`TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/`（case/run/results/verdict/audit.json）、`docs/m30669/audit_r1_bem_hulme_hemisphere_lowka.md`、已验证带内 harness `tensorbem.benchmarks.hulme_hemisphere_case`。 |
| 2 | 开工三查（记录见 `docs/m31302/three_checks_m31302.json`）：① knowledge_base 搜索端点 `engine_offline`（8021 拒连），改走 capability 台账 + PostgreSQL 只读通道——TensorBEM **0 条**（台账 503 条全在 DEM/FVM/DG/LBM/SPH）；② negative_knowledge_ledger 的 API 搜索对 `Hulme`/`TensorBEM` 命中 0 条，但库内同锚点失败单 **12+ 条**（m30601/30713/30744 等，失败原因均为 *result 未提供 checks.reason*——本单 finish 因此必须带 checks）；③ oss_solutions 命中 id=437（`CASE-BEM-HULME-HEMISPHERE`，方法谱系/CHIEF-vs-lid/诚实部分分），其 conventions 明确写着 *ka=k*a=nu*a*——正是本单违反的约定；feature_ledger 里有 `CASE-BEM-HULME-HEMISPHERE` 与 `CASE-BEM-HULME-DIFF-VERIF` 两条 slug。 |
| 3 | 写探针脚本先算后写：在 256 面元上同时跑 `nu=ka²` 与 `nu=ka/a` 两臂，直接证伪/证实频率约定（`docs/m31302/probe_nu_convention_m31302.py`，输出 `probe_nu_convention_m31302.json`）。 |
| 4 | 修驱动：LOWKA / RAD / 根目录 run_benchmark.py 三处 `nu` 约定改正，并启用内部 CHIEF 空场方程（与已验证带内 harness 一致）。 |
| 5 | 跑本单主算（集群 cj9945，节点 n330）：4 个 ka × 1024 面元 + 4 个 ka × 256 面元 + 3 个 ka→0 端点 + 4×4 参考截断阶梯 + 4 个 legacy 对照臂。 |
| 6 | 跑独立轴与灵敏度（集群 cj9946）：capytaine 3.1.dev0 第三方求解器（256/1024 面元双阶梯）+ 256/1024/4096 面元网格阶梯。 |
| 7 | 写回归测试 `tests/test_bem_hulme_lowka_first_verification.py`（AST 扫描禁止 `nu = ka**2` 复活 + 物理级断言）。 |
| 8 | 生成图（系数-ka 曲线、误差预算、ka→0 端点、扬荡辐射势场云图）并注入报告。 |

**关键设置.** 求解器参数 `nu = ka/a`（波数），内部 CHIEF 空场方程 `chief_points="auto"`，
`modes=(0,2)`（surge, heave），归一化用精确 ∇；参考在运行时以 144 项（阶梯 48/96/144/192）求值。

**工具链.** Python 3.11.6 / numpy 2.0.1（主算在集群节点 n330 上跑，节点 numpy 2.0.1；本机 numpy 2.4.6，见 §5 第 7 条）/
loongarch64；求解与算例脚本 `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/{run,study_m31302}.py`；
第三方裁判 capytaine 3.1.dev0；pytest 回归守卫。

**预注册判据（先于任何数字固定）.** G1 每个 ka 的 A11 与 A33 相对误差 ≤ 5.000 %；
G2 几何前置 `|∇_mesh/∇−1|<2 %` 且 `|A_wp/(πa²)−1|<2 %`；G3 参考自收敛 144→192 项漂移 < 2.5e-3；
G4 256 面元不得比 1024 面元更差；G5 ka→0 端点必须趋近**偶模（刚盖）双重体级数** 0.830954
（而非 30601 case 文本里的 8/9 = 0.8889）。任一门失败即 FAIL，不事后放宽。

## ③ 计算结果（数字表，程序化注入零手抄）

### 3.1 主算：1024 面元（case 网格），逐 ka 对照 Hulme (1982) 多极级数

| ka | 面元 | cond | 残差 | A11/(ρ∇) got | A11 ref | A11 误差 | A33/(ρ∇) got | A33 ref | A33 误差 | A11 ≤5 % | A33 ≤5 % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| 0.05 | 1024 | 2.13 | 1.90e-05 | 0.508433 | 0.510235 | 0.353 % | 0.874635 | 0.876370 | 0.198 % | ✓ | ✓ |
| 0.1 | 1024 | 2.19 | 1.84e-05 | 0.520411 | 0.522322 | 0.366 % | 0.861148 | 0.862736 | 0.184 % | ✓ | ✓ |
| 0.2 | 1024 | 2.32 | 1.80e-05 | 0.549358 | 0.551533 | 0.394 % | 0.792599 | 0.793834 | 0.156 % | ✓ | ✓ |
| 0.5 | 1024 | 2.62 | 1.94e-05 | 0.640911 | 0.643897 | 0.464 % | 0.585444 | 0.586085 | 0.109 % | ✓ | ✓ |

最差相对误差 = **0.464 %**（门 5.000 %）。

### 3.2 网格细化控制（256 面元）

| ka | 面元 | A11 got | A11 误差 | A33 got | A33 误差 |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 256 | 0.503029 | 1.412 % | 0.869391 | 0.796 % |
| 0.1 | 256 | 0.514692 | 1.461 % | 0.856339 | 0.741 % |
| 0.2 | 256 | 0.542870 | 1.571 % | 0.788840 | 0.629 % |
| 0.5 | 256 | 0.632079 | 1.835 % | 0.583468 | 0.446 % |

### 3.3 legacy 对照臂（30601 驱动约定 `nu = ka²`，与本次主算同网格）

| ka | 传入 nu | 实际求解的 ka | A11 got | A11 误差 | A33 got | A33 误差 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.0025 | 0.0025 | 0.498755 | 2.250 % | 0.837623 | 4.421 % |
| 0.1 | 0.0100 | 0.0100 | 0.500178 | 4.239 % | 0.851838 | 1.263 % |
| 0.2 | 0.0400 | 0.0400 | 0.506260 | 8.209 % | 0.873267 | 10.006 % |
| 0.5 | 0.2500 | 0.2500 | 0.565610 | 12.158 % | 0.753268 | 28.525 % |

（对照臂复现了 30601 已提交结果的数值，并显示它们对应的是**另一个频率**。）

### 3.4 ka→0 端点探针（256 面元）

（端点是**渐近**的：ka 越小偏离越小，求解器与多极级数的偏离同号同量级，两者在小 ka 处
彼此远好于各自与端点的偏离——例如 ka=0.02 处求解器比端点高 3.220 %，
而同一 ka 处参考本身比端点高 4.075 %；
ka=0.005 处求解器只差 0.855 %。）

| ka | A33/(ρ∇) got | A33 ref | 相对偶模刚盖级数 0.830954 |
|---:|---:|---:|---:|
| 0.005 | 0.838056 | 0.845035 | +0.855% |
| 0.01 | 0.846544 | 0.853590 | +1.876% |
| 0.02 | 0.857711 | 0.864813 | +3.220% |

### 3.5 参考截断自收敛（144→192 项）

| ka | 漂移 | ≤ 2.5e-3 |
|---:|---:|:--:|
| 0.05 | 3.598e-06 | ✓ |
| 0.1 | 3.612e-06 | ✓ |
| 0.2 | 3.592e-06 | ✓ |
| 0.5 | 3.634e-06 | ✓ |

### 3.6 网格阶梯（256 / 1024 面元；4096 面元 rung **未取得**，见下）

> **4096 面元 rung 的诚实说明.** 集群两个节点（n330 / n315）在 N=4096 的稠密复数求解中
> 均以 `malloc(): invalid size (unsorted)` 崩溃（作业 cj9946 / cj9953），该 rung 未取得；
> 这也是本仓既有的未偿债务（`docs/CASE-BEM-HULME-HEMISPHERE-RUNG4096.md` 状态 INCOMPLETE，
> 更早的 cj4699 从未出队）。因此本单的离散化证据是 256→1024 两档阶梯（带内两端）+
> 裁判（capytaine）自身阶梯 + 仓内带内算例（1024 面元在 ka ≤ 2 上 ≤ 1.15 %）。

| ka | 面元 | A11 got | A11 误差 | A33 got | A33 误差 |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 256 | 0.503029 | 1.412 % | 0.869391 | 0.796 % |
| 0.05 | 1024 | 0.508433 | 0.353 % | 0.874635 | 0.198 % |
| 0.5 | 256 | 0.632079 | 1.835 % | 0.583468 | 0.446 % |
| 0.5 | 1024 | 0.640911 | 0.464 % | 0.585444 | 0.109 % |

### 3.7 第三方独立轴（capytaine 3.1.dev0，1024 面元）

| ka | capytaine A11 | capytaine A33 | A11 误差 vs 参考 | A33 误差 vs 参考 | 裁判自身漂移 (256→1024) |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.521558 | 0.890487 | 2.219 % | 1.611 % | 1.178 % |
| 0.1 | 0.533867 | 0.876406 | 2.210 % | 1.585 % | 1.145 % |
| 0.2 | 0.563623 | 0.806249 | 2.192 % | 1.564 % | 1.073 % |
| 0.5 | 0.657419 | 0.595963 | 2.100 % | 1.686 % | 1.270 % |

### 3.7b 三方一致性（Hulme 参考 / TensorBEM / capytaine）

| ka | 量 | 参考 | TensorBEM (1024) | capytaine (1024) | TensorBEM 误差 | capytaine 误差 | 三方最大离散 | ≤ 5 % |
|---:|---|---:|---:|---:|---:|---:|---:|:--:|
| 0.05 | A11 | 0.510235 | 0.508433 | 0.521558 | 0.353 % | 2.219 % | 2.219 % | ✓ |
| 0.05 | A33 | 0.876370 | 0.874635 | 0.890487 | 0.198 % | 1.611 % | 1.611 % | ✓ |
| 0.1 | A11 | 0.522322 | 0.520411 | 0.533867 | 0.366 % | 2.210 % | 2.210 % | ✓ |
| 0.1 | A33 | 0.862736 | 0.861148 | 0.876406 | 0.184 % | 1.585 % | 1.585 % | ✓ |
| 0.2 | A11 | 0.551533 | 0.549358 | 0.563623 | 0.394 % | 2.192 % | 2.192 % | ✓ |
| 0.2 | A33 | 0.793834 | 0.792599 | 0.806249 | 0.156 % | 1.564 % | 1.564 % | ✓ |
| 0.5 | A11 | 0.643897 | 0.640911 | 0.657419 | 0.464 % | 2.100 % | 2.100 % | ✓ |
| 0.5 | A33 | 0.586085 | 0.585444 | 0.595963 | 0.109 % | 1.686 % | 1.686 % | ✓ |

（capytaine 与 TensorBEM **零行共享**：不同 Green 函数（Delhommeau vs Kelvin/Havelock）、
不同面元法（Hess-Smith vs 常面元 BIE）、不同代码；参考是 Hulme (1982) 方法的仓内重推导，
与 TensorBEM 共享 `wave_function_3d` 内核。因此三方一致才是"物理对"的证据，
两方一致不是。）

### 3.8 预注册门

| 门 | 判据 | 实测 | 判定 |
|---|---|---|:--:|
| G1 | 每个 ka 的 A11/A33 误差 ≤ 5.000 % | 0.464 % | ✓ |
| G2 | 几何前置 < 2 % | ∇_mesh 偏差 0.587 %，水线面积偏差 0.161 % | ✓ |
| G3 | 参考 144→192 漂移 < 2.5e-3 | 3.634e-06 | ✓ |
| G4 | 256 面元不劣于 1024 面元 | ka=0.05: 1.412 % → 0.353 %; ka=0.1: 1.461 % → 0.366 %; ka=0.2: 1.571 % → 0.394 %; ka=0.5: 1.835 % → 0.464 % | ✓ |
| G5 | ka→0 端点趋近 0.830954 | +3.220% | ✓ |

## ④ 结果图

![fig1_coefficients_vs_ka.png](fig1_coefficients_vs_ka.png)

*浮半球附加质量系数 vs ka：Hulme (1982) 多极级数（黑）、修正后 TensorBEM 1024 面元（蓝）、legacy 驱动 nu=ka² 对照臂（红虚线）、±5 % 带（浅蓝）*

![fig2_error_budget.png](fig2_error_budget.png)

*误差预算：两种量各自的 |rel err| vs ka，含 5 % 门（点线）、网格阶梯、capytaine 第三方轴与 legacy 对照臂*

![fig4_heave_potential_field.png](fig4_heave_potential_field.png)

*场量云图：ka=0.05 时 1024 面元浮半球表面的垂荡辐射势模 |φ|（三角网格，viridis 色标）*

零频率端点图（fig3）见仓库路径 `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/figures/fig3_zero_frequency_endpoint.png`（平台报告载荷有 ~250 kB 上限，故只内嵌三张必需图）。


## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **最大的坑：`nu` 是波数，不是无量纲频率。** `solve_radiation_3d` 内部取 `ω = √(g·ν)`，
   故 `ν = ω²/g = k = ka/a`。30601/31029 三处驱动写成 `ka²`，求解频率差 20 倍（ka=0.05），
   却与 `ka` 处参考比较，得到"4.42 % 通过"的假 PASS。本单修好后同一网格同一求解器
   最差误差 0.464 %。**教训：任何把无量纲量当频率传给求解器的
   代码，都必须有一行 "同族 harness 对账" 的测试**（本单已加 AST 扫描守卫）。
2. **参考不是印刷数字，是"方法的重推导"。** Hulme (1982) 原文付费墙下无法转录，本仓参考
   是该方法的重新推导，与求解器共享 `wave_function_3d` 内核；因此"求解器 vs 参考"的一致性
   本身不能证明物理正确。本单补了 **capytaine 3.1.dev0 第三方轴**（零行共享）以及
   **偶模刚盖双重体级数**端点轴来把这个问题变成可判定的。
3. **30601 case 文本里的 8/9 = 0.8889 不是浮半球 ka→0 端点。** 三个独立方法一致给出
   0.830954（偶模刚盖级数 0.8309541476、解析多极级数 ka=1e-4 时 0.831537、求解器 ka→0 探针），
   涨荡端点是 0.5（压力释放端点）而不是 0。本单**只更正文档与工件里的错误端点数值**，
   评分用的参考值与容差一字未动。
4. **适用与不适用.** 结论适用于：深水、无限大自由面、ka ≤ 0.5、常面元 Kelvin/Havelock BIE +
   内部 CHIEF。不适用于：有限深度、ka > 2 的带（既有 honest-FAIL 记录：1024 面元在 ka>2 失配，
   见 `benchmarks/verified/casepool_bem_hulme_hemisphere/band_extension/`）、有航速、粘性。
5. **4096 面元 rung 未取得（诚实记录）.** 集群两节点在 N=4096 处堆损坏崩溃（cj9946 / cj9953），
   故离散化证据止于 256→1024 两档（ka=0.05：1.412 %→0.353 %；ka=0.5：1.835 %→0.464 %，
   细化 4 倍误差降约 4 倍），外加 capytaine 裁判自身 256→1024 漂移 ≤ 1.27 %。
   要关闭这一档需要修 `solve_radiation_3d` 的稠密求解路径（不是本单范围）。
6. **生态摩擦（如实记录）.** ① knowledge_base 搜索端点 `engine_offline`（8021 拒连），
   开工三查只能靠 `negative_knowledge_ledger` / `oss_solutions` / capability 台账的
   PostgreSQL 只读通道完成；② capability 台账里 **TensorBEM 0 条**（503 条全在 DEM/FVM/DG/LBM/SPH），
   本单的辐射/附加质量能力在台账上是空白，需靠 finish 的 capability_delta 补登记；
   ③ 集群递交第一次 **静默空跑**：`cmd` 里的 `cd /root/tp-agent/work/m31302` 在节点上不存在，
   而 `| tee` 把退出码吃掉，作业显示 succeeded 却没有产物——已改为在作业仓库目录内直接执行
   并显式回显 `EXIT=$?`；④ 本机 shell 120 s 收割，长算例必须走 run_compute；
   ⑤ capytaine **未装在集群节点上**（节点只有 numpy/scipy），第三方轴只能在本机跑，
   而本机 shell 120 s 收割，因此 capytaine 扫描按 ka 分两段跑（脚本已支持 `--ka` 与增量落盘）；
   ⑥ 集群节点 numpy 2.0.1 与本机 2.4.6 不同，且节点在 N=4096 处堆损坏（见 §5 第 5 条）。
7. **节点与本机的数值栈不同.** 主算在集群节点（numpy 2.0.1）上完成，本机为 numpy 2.4.6；节点上 `numpy.linalg.lstsq` 的 stationarity 审计告警被求解器自带守卫捕获并改走 Householder QR 路径恢复（残差仍为 1.9e-5 量级）。本单以节点结果为准并在工件里记录了环境。

## ⑥ 误差判定（关键量 vs 基准，逐项）

基准：Hulme (1982) 波自由多极级数（运行时求值，144 项），容差 5.000 %。

| ka | 量 | got | ref | rel err | < 3 %？ | ≤ 5 %？ |
|---:|---|---:|---:|---:|:--:|:--:|
| 0.05 | A11 | 0.508433 | 0.510235 | 0.353 % | 是 | 是 |
| 0.05 | A33 | 0.874635 | 0.876370 | 0.198 % | 是 | 是 |
| 0.1 | A11 | 0.520411 | 0.522322 | 0.366 % | 是 | 是 |
| 0.1 | A33 | 0.861148 | 0.862736 | 0.184 % | 是 | 是 |
| 0.2 | A11 | 0.549358 | 0.551533 | 0.394 % | 是 | 是 |
| 0.2 | A33 | 0.792599 | 0.793834 | 0.156 % | 是 | 是 |
| 0.5 | A11 | 0.640911 | 0.643897 | 0.464 % | 是 | 是 |
| 0.5 | A33 | 0.585444 | 0.586085 | 0.109 % | 是 | 是 |

**显式回答「是否 < 3 %」**：8 / 8
个关键量（A11/A33 × 4 个 ka）的相对误差 **< 3 %**；最差一项 **0.464 %**
（ka=0.5，A11），**是 < 3 % 的**，且同时全部 ≤ 5 % 的验收门。

**最终判定：PASS**（锚点 `BEM-HULME-HEMISPHERE-LOWKA`，mission 31302）。
fail_stage = None；failure_reason = None。


---

## 工件路径

| 工件 | 内容 |
|---|---|
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py` | 修好的 case 驱动（nu = ka/a + CHIEF），产出 results.json / verdict.json |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/results.json` | 逐 ka 单元、网格/参考阶梯、ka→0 端点探针、legacy 对照臂、五道门 |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/verdict.json` | 机器判定（重写） |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py` | 独立轴与灵敏度研究（capytaine + 网格阶梯） |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.json` | 上述研究的数字 |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/figures/` | 4 张图（PNG） |
| `TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/case.json` | 规格（含更正记录与 mission 判据） |
| `tests/test_bem_hulme_lowka_first_verification.py` | 回归守卫（AST 禁 `nu = ka**2` + 物理级断言） |
| `docs/m31302/REPORT.md` | 本报告 |

## 复现

```bash
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py \
    --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py \
    --stage evidence --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py \
    --stage figures --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
python3 -m pytest tests/test_bem_hulme_lowka_first_verification.py -q
```
