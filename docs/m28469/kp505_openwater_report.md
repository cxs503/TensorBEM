# W55 · paper-exp · propeller-openwater-bem：KP505 敞水数据抄录与涡格 BEM 对标（销项报告）
## 1. 案例介绍（物理背景 / 几何 / 参数表）
**物理背景**。KP505 是 KRISO 为 KCS 集装箱船设计的五叶定距桨（FPP），Tokyo 2015 CFD Workshop 敞水基准桨。敞水无量纲系数：

    K_T = T/(ρ n² D⁴),   K_Q = Q/(ρ n² D⁵),   η₀ = J·K_T/(2π·K_Q),   J = V_a/(n·D)

**几何（表 1 逐字转录，p.6）**：

| p.6 原文整行 |
|---|
| `Propeller Type FPP Ae/Ao 0.800` |
| `No. of Blades 5 Rotation Right Hand` |
| `Diameter (m) 0.25 Hub Ratio 0.18` |
| `P/D (mean) 0.950 Section NACA66` |

**锚（表 2 实验列，p.10 逐字转录）**。表题 `Table 2. Comparison of CFD and Experimental Results (columns 'Experimental')`，页码 10，来源 H. Iftikhar, A. C. Takinaci, 'Performance Prediction of KP505 Propeller Using Lifting Line Theory and RANS', X International Conference on Computational Methods in Marine Engineering (MARINE 2023), CIMNE, DOI 10.23967/marine.2023.120（DOI 10.23967/marine.2023.120），溯源深度：SECONDARY_REPRODUCTION。下列 10 行为 p.10 原文整行：

| p.10 原文整行 |
|---|
| `0.1 0.479 0.644 0.494 0.683 3.06% 5.73%` |
| `0.2 0.432 0.590 0.447 0.636 3.24% 7.22%` |
| `0.3 0.382 0.554 0.392 0.585 2.64% 5.32%` |
| `0.4 0.330 0.500 0.343 0.530 3.73% 5.72%` |
| `0.5 0.278 0.473 0.290 0.471 4.23% 0.50%` |
| `0.6 0.225 0.414 0.241 0.409 6.49% 1.26%` |
| `0.7 0.173 0.356 0.193 0.342 10.31% 4.01%` |
| `0.8 0.120 0.288 0.141 0.270 15.17% 6.66%` |
| `0.9 0.063 0.152 0.087 0.192 27.60% 20.89%` |
| `1 0.030 0.094 0.029 0.108 2.27% 13.25%` |

**η₀ 锚列（由转录列程序化计算，`eta0 = 5·J·KT/(π·10KQ)`）**：

| J | K_T(锚) | 10K_Q(锚) | η₀(锚) |
|---|---|---|---|
| 0.1 | 0.494 | 0.683 | 0.115114 |
| 0.2 | 0.447 | 0.636 | 0.223718 |
| 0.3 | 0.392 | 0.585 | 0.319942 |
| 0.4 | 0.343 | 0.530 | 0.412001 |
| 0.5 | 0.290 | 0.471 | 0.489967 |
| 0.6 | 0.241 | 0.409 | 0.562685 |
| 0.7 | 0.193 | 0.342 | 0.628709 |
| 0.8 | 0.141 | 0.270 | 0.664914 |
| 0.9 | 0.087 | 0.192 | 0.649054 |
| 1 | 0.029 | 0.108 | 0.42736 |

设计点 J = 0.7：K_T = 0.193，10K_Q = 0.342，η₀ = 0.628709；效率峰值 J = 0.8，η₀ = 0.664914。

**几何字段**：

- **diameter_m** = 0.25（状态 VERIFIED）：official KCS workshop geometry archive member 'KP505/KP505_modelScale_250mm.igs' (link text 'Propeller Geometory' on t2015.nmri.go.jp/kcs_gc.html) states the model diameter D = 250 mm; independently quoted from the source paper Table 1 (page 6): 'Diameter (m) 0.25'
- **blade_count_Z** = 5（状态 VERIFIED_SECONDARY）：source paper Table 1 (page 6): 'No. of Blades 5'
- **P_over_D** = None（状态 WITHHELD）：the only reachable statement is the source paper Table 1 (page 6): 'P/D (mean) 0.950', which is not confirmed by any official document reachable here and is not used as a criterion value; deriving P/D from the IGES needs blade-section pitch angles (not done in this deliverable)
- **AE_over_A0** = None（状态 WITHHELD）：the only reachable statement is the source paper Table 1 (page 6): 'Ae/Ao 0.800', conflicting with the workshop geometry package and with the value commonly quoted for KP505; the developed-area ratio cannot be measured on the 3-D surface without un-wrapping cylindrical sections, so it stays WITHHELD

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）
1. **抄录**：`tools/build_kp505_openwater_anchor.py` 用 pypdf 从已提交的 `benchmarks/anchors/sources/kp505_marine2023_iftikhar.pdf` 提取含 `Table 2. Comparison of CFD and Experimental Results` 的页，逐字写盘 `kp505_marine2023_p10_table2.txt`，再解析 10 行数据；每行 JSON 保留自己的 verbatim 源行。PDF/transcript 的 sha256 均记录在工件中。本单以 `--check` 只读复验：`artefact up to date`（工件与源逐字节一致）。
2. **换算**：η₀ 由 `eta0 = J·KT/(2π·KQ)`（`KQ = 10KQ/10`）程序化计算，JSON 同时存 `eta0` 与 `eta0_recomputed` 及残差（0.0，float-exact）。
3. **几何**：官方 KCS workshop 几何档案（`KP505_modelScale_250mm.igs`，成员名即 D = 250 mm）与表 1（`No. of Blades 5`、`Diameter (m) 0.25`）逐字转录；P/D 与 AE/A0 因无官方可及文本而 WITHHELD。
4. **BEM 对标（本单重跑）**：`src/tensorbem/propeller.py` 涡格升力面，主配置 `n_radial=16 / n_chord=2 / wake=geometric / wake_length=1.0 / rev_per_second=10 / thickness_ratio=0.06 / viscous=true / radial=cosine / root_chord_offset=0.12`；设计 J 由锚表 η₀ 峰值程序化取 J = 0.8。本单以 `python -m tensorbem.benchmarks.kp505_openwater_bem` 重跑全量（10 点扫掠 + 径向/弦向 GCI 梯级 + 尾涡模型/长度研究），重跑输出与已提交 `verdict.json`/`points.csv` 逐点一致（见 §3.4 复验表）。
5. **机检**：`tools/verify_kp505_openwater_mission.py` 对全部量化判据做只读机检，输出 `benchmarks/anchors/kp505_openwater_mission_check.json`（本单沿用，判据未动）。

## 3. 计算结果（脚本注入，零手抄）
### 3.1 锚 J 网格全点对标（10/10，含不达标点）

| J | K_T(BEM) | K_T(锚) | ΔK_T% | 10K_Q(BEM) | 10K_Q(锚) | Δ10K_Q% | η₀(BEM) | η₀(锚) | Δη₀% | 动量门 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.528569 | 0.494 | +7.00 | 0.652898 | 0.683 | -4.41 | 0.128848 | 0.115114 | +11.93 | ok |
| 0.2 | 0.473426 | 0.447 | +5.91 | 0.610384 | 0.636 | -4.03 | 0.246887 | 0.223718 | +10.36 | ok |
| 0.3 | 0.416253 | 0.392 | +6.19 | 0.559887 | 0.585 | -4.29 | 0.354975 | 0.319942 | +10.95 | ok |
| 0.4 | 0.357049 | 0.343 | +4.10 | 0.501407 | 0.530 | -5.39 | 0.453334 | 0.412001 | +10.03 | ok |
| 0.5 | 0.295815 | 0.290 | +2.01 | 0.434943 | 0.471 | -7.66 | 0.541226 | 0.489967 | +10.46 | ok |
| 0.6 | 0.232551 | 0.241 | -3.51 | 0.360495 | 0.409 | -11.86 | 0.616015 | 0.562685 | +9.48 | ok |
| 0.7 | 0.167257 | 0.193 | -13.34 | 0.278063 | 0.342 | -18.70 | 0.670131 | 0.628709 | +6.59 | ok |
| 0.8 | 0.0999328 | 0.141 | -29.13 | 0.187647 | 0.270 | -30.50 | 0.678074 | 0.664914 | +1.98 | ok |
| 0.9 | 0.0305785 | 0.087 | -64.85 | 0.0892461 | 0.192 | -53.52 | 0.490782 | 0.649054 | -24.38 | ok |
| 1 | -0.0408059 | 0.029 | -240.71 | -0.017139 | 0.108 | -115.87 | 3.78928 | 0.42736 | +786.67 | FAIL |

**符号与量级一致性（判据③）**：ΔK_T、Δ10K_Q 在 J ≤ 0.6 为正、J ≥ 0.7 为负，交叉点 J ≈ 0.55–0.6；Δη₀ 在 J ≤ 0.8 为 +2%…+12%，J = 0.9 转负。单一物理解释：重建几何（等平均螺距、平板无拱度、按 Ae/Ao 反推弦长）在低 J 给出偏大载荷、在高 J 的零推力 J 偏低——不是随机噪声。

### 3.2 面元密度：GCI（r = 2）

径向一阶（p ≈ 1），K_T 的 GCI_fine 约 7.1–8.1%（J = 0.4/0.7/0.9），**比判据①的 3% 带还宽**；弦向细化几乎不动 K_T（GCI ≤ 3.3%）。取 Richardson 外推（J=0.7：K_T = 0.1493，锚 0.193）偏差反而更大——本次失败不能归咎于“网格还不够细”，是径向格式精度 + 几何/模型缺口。

### 3.3 尾涡模型与敏感度（把假设量化，不藏）

`geometric` 是唯一在 J 全段保持物理自洽的尾涡模型；`kinematic`/`induced` 在低 J 崩溃（`tan(beta_w) = J/(2πr) → 0` 时螺旋涡退化为同心圆）。尾涡长度 0.5→2.0 D 对 K_T 影响约 1–2%，相对几何缺口是二阶量。敏感度：t/c 0.04↔0.08、转数 8↔12 rev/s 影响在 1% 量级；去掉粘性后 K_T 略升、10K_Q 明显下降（J=0.7 时 η₀ 由 0.670 抬到 0.784），证明粘性剖面阻力必须进 K_Q。

### 3.4 重跑复验（本单增量证据）

本单以同一驱动重跑全量研究，重跑输出与已提交工件逐点一致：

| 复验项 | 已提交工件 | 重跑输出 | 一致? |
|---|---|---|---|
| verdict.status | `FAIL` | `FAIL` | ✅ |
| failed_criteria | `['C1','C2']` | `['C1','C2']` | ✅ |
| C1 设计 J=0.8 ΔK_T | -29.125671222801053 % | -29.125671222801053 % | ✅ |
| C2 最差 Δη₀ (J=1.0) | 786.671768889141 % | 786.671768889141 % | ✅ |
| 10 点 K_T/10K_Q/η₀ | 见 §3.1 | 逐点 <1e-12 | ✅ |
| points.csv | 已提交 | 重跑 | 逐字节一致 | ✅ |

复验命令：`PYTHONPATH=src python -m tensorbem.benchmarks.kp505_openwater_bem /tmp/kp505_rerun`（本机 <10 min 短测，未压集群）。

## 4. 结果图
图 1：锚敞水曲线 K_T(J)、10K_Q(J)、η₀(J)，标出设计点（J=0.70）与峰值（J=0.80）；图 2：涡格 BEM 对锚的全点偏差（ΔK_T、Δ10K_Q、Δη₀ vs J），含 3%/5% 判据带；图 3：径向 GCI 与 J=0.7 处 K_T 敏感度。

关于场量云图：本算例的判定量是**积分敞水系数**（K_T/K_Q/η₀）与它们对锚的偏差，可比值就是这些系数与偏差曲线；桨叶表面速度势/压力场本身不是判定对象，且涡格升力面输出的是集中涡/载荷而非连续场，画云图不产生判定信息，因此用「锚曲线 + 偏差曲线 + 收敛梯级」替代——不硬湊云图。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）
- **溯源缺口（最大局限）**：主源（KRISO/KCS-workshop EFD 表、Hino 2005 会议录）在本沙箱不可达（egress 白名单），锚为 SECONDARY_REPRODUCTION——Iftikhar & Takinaci 2023 表 2 的“Experimental”列，该文未注明其来源；用于精度声明前必须对 KRISO 表复核。
- **几何缺口**：P/D 与 AE/A0 只有表 1 单源陈述（`P/D (mean) 0.950`、`Ae/Ao 0.800`），与官方 KP505 常见值冲突，故 WITHHELD；IGES 直接测 D/Z 失败（NURBS 控制笼给出 440 mm 对 250 mm、仅 2 个近尖簇），如实记录为 UNRELIABLE。
- **BEM 缺口**：公开主尺度只有 6 个标量，弦长/径向螺距分布与 NACA66 拱度均缺，剖面为平板；J=1.0 处 K_T < 0、动量门失败，该点按非物理报告而非丢弃。
- **数值精度**：源表 KT/10KQ 仅 3 位小数，η₀ 继承 ~1e-3 相对分辨率；判据作用于存储 η₀ 与其从存储 KT/10KQ 的重算（float-exact），不对手抄列。
- **重跑范围**：本单重跑为全量研究（含 GCI 与尾涡研究），但未改动任何求解器/判据代码，重跑仅作复验；若后续要缩小 BEM 缺口需补几何（弦长/螺距分布/拱度），属新实验。

## 6. 误差判定（关键量 vs 基准，逐项）
**判据（动手前固定，禁改）**：①设计 J 处 |ΔK_T| ≤ 3%；②全 J 域 |Δη₀| ≤ 5%；③全点报、偏差符号与量级一致。

- **C1（设计 J = 0.8）**：|ΔK_T| = 29.13%（实测 -29.13%） vs 判据 3% → **否（未达标）**。
- **C2（全 J 域）**：最差 |Δη₀| = 786.67%（J = 1，该点已超涡格物理域）；只取物理域 J ≤ 0.9 时最差 = 24.38%；5% 带内 1/10 点 → **否（未达标）**。
- **C3（全点报）**：10/10 点全报，偏差符号与量级一致 → **是**。

**转录判据（独立于 BEM 判据）**：η₀ = J·KT/(2π·KQ) 复算残差 0.0e+00（<1e-6 ✅）；≥8 个 J 点（10 点 ✅）；设计 J = 0.7 在列（✅）；逐点带表号与引句（✅）。

**结论**：verdict = **FAIL**（未过 C1/C2），honest FAIL 如实落工件并写明差距；转录判据（引句/表号/页码/≥8 点/换算残差 <1e-9/量纲齐次/6 位有效数字）全部通过。误差 vs 基准：设计点 ΔK_T = -29.13%（>3%），全域最差 Δη₀ = 786.67%（J=1.0，非物理域），物理域最差 24.38%（>5%）——**均未 <3%**，且差距已定位为几何/模型缺口而非离散不足。
