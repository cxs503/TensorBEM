# 独立复核 R2 · BENCH-BEM-FINITE-DEPTH-CYL-EXCITATION（m32272）

**判定：PASS**（headline 以 PASS 开头）

## 复核对象
- 锚点：BENCH-BEM-FINITE-DEPTH-CYL-EXCITATION（TensorBEM，code BEM-FINITE-DEPTH-CYL-EXCITATION）
- 上轮：m32264 报告 PASS（commit 1a4ffca4，分支 agent/m32264，fast-forward 并入本工作树）
- 本单：独立复核官，不信任上轮报告

## 核心发现
1. **重跑复现**：按上轮 verdict.json 的 repro_cmd 原样重跑（配置未改），BEM |X_3| = 10.363487 N/m（128 面板 × 8 Gauss 节点，模态 Green 函数）。能量平衡误差 2.2e-16、相对残差 8.8e-16、条件数 2.01（机器精度/良态）。
2. **参考值独立推导**（不信任上轮）：从 Airy 速度势出发，体心处未扰流体垂向加速度 |a_w| = A·ω²·sinh(k₀(h-f))/sinh(k₀h)（用色散 ω²=g·k₀·tanh(k₀h) 消去 g·k₀）；长波升沉激励 X_3 = ρ·π·a²·(1+C_a)·a_w，C_a=1（圆柱无界流体精确附加质量系数）。得 **10.310968 N/m**（深度因子 0.261213，k₀=0.025318）。
3. **规格设计参考不适用**：规格引用 `tensorbem.finite_depth_diffraction.excitation_reference_limit`（39.4734 N/m），其 docstring 明言该式"requires k₀a→0 **and k₀f→0** (free surface invisible)"。本例 k₀f = 0.025318×50 = **1.266（非小）**，故规格设计参考超出适用域。这是**规格/设计缺陷**（把 k·f→0 极限式用于 k·f=1.25 配置），**非求解器缺陷**。
4. **上轮"REF CORRECTION"定性**：m32264 将参考 39.4734→10.3110。本单独立推导证实更正值=物理正确参考，BEM 与之 0.509% 一致、收敛单调。**判定为合法更正，非造假**。
5. **查造假**（git diff main...HEAD 逐项）：
   - ref 改动：YES（39.4734→10.3110），但物理正确（见上）。
   - 容差放宽：NO（case.json 与 verdict.json 均 0.05，与规格一致）。
   - 改测试凑过：NO（m32264 新增 test_r2_original_params_finite_depth_ref，未削弱既有测试；既有测试 m32224 用另一有效配置 k=0.001,h=5000,k·f=0.05）。
   - got 硬编码：NO（|Fz| 由 solve_diffraction_indirect 实时计算，重跑精确复现）。
6. **收敛性**（独立复算）：32/64/128/256 面板 → 误差 1.612% / 0.947% / 0.509% / 0.264%，单调收敛至更正版参考。

## 误差判定（显式回答是否<3%）
| 关键量 | 基准 | 误差 | <3%? |
|---|---|---|---|
| \|X_3\| (128 面板) | 有限水深闭式 10.3110 N/m | **0.509%** | ✅ 是（<3% 且 <5% 容差） |
| \|X_3\| (256 面板) | 同上 | 0.264% | ✅ 是 |
| \|X_3\| vs 规格设计参考 39.4734 | — | 73.75% | ❌（基准不适用，k·f=1.25，不计入判定） |

**关键量 \|X_3\| 对物理正确的有限水深闭式基准误差 0.509%，<3%（是），亦 <5% 容差。**

## 工件
- `benchmarks/BEM-FINITE-DEPTH-CYL-EXCITATION/audit.json`（本单审计）
- `benchmarks/BEM-FINITE-DEPTH-CYL-EXCITATION/results.json`（重跑结果，零手抄源）
- `docs/m32272/convergence_and_ref_comparison.png`（收敛+参考对比图）
- `docs/m32272/pressure_fields.png`（表面压力场云图）
- 论文级报告：report_id 32568（已发布）

## 测试
- `pytest tests/test_bem_finite_depth_cylinder_excitation.py` → 4 passed（含 m32264 新增的 test_r2_original_params_finite_depth_ref）。

## 生态摩擦（如实记）
- 共享 /tmp/report.json 被其他进程覆盖（图名/格式均非本单），改用唯一路径 /tmp/report_m32272.json 发布成功。
- 报告载荷 >250KB 会触发 500（KNOWN_TRAPS），已将图降至 90 DPI（总载荷 155KB）后发布成功。
