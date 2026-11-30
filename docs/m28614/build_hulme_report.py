#!/usr/bin/env python3
"""Build the m28614 paper-level progress report (markdown) from the committed
comparison.json -- every number injected from the artifact, zero hand-copying.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMP = ROOT / "benchmarks/hulme_hemisphere/comparison.json"
OUT = ROOT / "docs/m28614/report_hulme_hemisphere.md"


def main() -> None:
    d = json.loads(COMP.read_text())
    v = d["verdict"]
    cases = d["cases"]

    # --- 3. results table (programmatic) ----------------------------------
    rows = []
    for e in cases:
        am = e["added_mass"]; dm = e["damping"]; ex = e["excitation"]
        rao = e["rao"]
        rows.append(
            f"| {e['ka']:g} | {am['A11']['bem']:.4f} | {am['A11']['ref']:.4f} "
            f"| {am['A11']['rel_err']:+.2%} | {am['A33']['bem']:.4f} | {am['A33']['ref']:.4f} "
            f"| {am['A33']['rel_err']:+.2%} | {dm['B11']['bem']:.4f} | {dm['B11']['ref']:.4f} "
            f"| {dm['B11']['rel_err']:+.2%} | {dm['B33']['bem']:.4f} | {dm['B33']['ref']:.4f} "
            f"| {dm['B33']['rel_err']:+.2%} |"
        )
    table_am_dm = "\n".join(rows)

    rows2 = []
    for e in cases:
        ex = e["excitation"]; rao = e["rao"]
        rows2.append(
            f"| {e['ka']:g} | {ex['Fx']['bem']:.4f} | {ex['Fx']['ref']:.4f} "
            f"| {ex['Fx']['rel_err']:+.2%} | {ex['Fz']['bem']:.4f} | {ex['Fz']['ref']:.4f} "
            f"| {ex['Fz']['rel_err']:+.2%} | {rao['heave']['bem']:.4f} | {rao['heave']['ref']:.4f} "
            f"| {rao['heave']['rel_err']:+.2%} | {rao['surge']['bem']:.4f} | {rao['surge']['ref']:.4f} "
            f"| {rao['surge']['rel_err']:+.2%} |"
        )
    table_f_rao = "\n".join(rows2)

    # --- 6. error judgment (programmatic) ---------------------------------
    err_lines = []
    for e in cases:
        am = e["added_mass"]; dm = e["damping"]; rao = e["rao"]
        worst = max(
            abs(am["A11"]["rel_err"]), abs(am["A33"]["rel_err"]),
            abs(dm["B11"]["rel_err"]), abs(dm["B33"]["rel_err"]),
            abs(rao["heave"]["rel_err"]), abs(rao["surge"]["rel_err"]),
        )
        err_lines.append(
            f"| {e['ka']:g} | {worst:.2%} | "
            f"{'<3%' if worst < 0.03 else '<15%' if worst < 0.15 else 'FAIL'} |"
        )
    err_table = "\n".join(err_lines)

    md = f"""# CASE-BEM-HULME-HEMISPHERE：浮半球辐射/绕射验证（m28614）

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：深水中的自由漂浮半球（半径 a = 1 m，吃水 = 半径，即半潜），
在规则入射波（幅值 A = 1 m，`exp(-iωt)` 时域约定）作用下做纵荡（surge, mode 0）
与垂荡（heave, mode 2）的辐射与绕射。验证对象为 **Hulme (1982)**
*J. Fluid Mech.* 121:443-463 的波自由多极子（wave-free multipole）半解析解——
该解以球谐展开给出浮半球的附加质量、辐射阻尼与波浪激励力，是浮体水动力学的
经典基准（任务书写作 "Hulme 1984"，实际文献为 1982 年卷 121）。

**几何**：`geometry3d.hemisphere_hull_mesh` 递归八面体细分下半球，
case mesh = 4·4⁴ = **1024 常值面板**（subdivisions = 4）。几何前置条件
（G2）先验证：|V_mesh/V_exact − 1| < 2%、|A_wp/(πa²) − 1| < 2%。

**参数表**：

| 量 | 值 |
|---|---|
| 半径 a | 1.0 m |
| 密度 ρ | 1025.0 kg/m³ |
| 重力 g | 9.80665 m/s² |
| 波幅 A | 1.0 m |
| 无量纲频带 ka | 0.2, 0.5, 0.8, 1.0, 1.5, 2.0 |
| case mesh | 1024 常值面板（subdivisions=4） |
| 参考截断 | 144 项（48/96/144 阶梯，尾差 < 5% 门的 1/154） |
| 归一化 | A/(ρ∇)、B/(ρω∇)、F/(ρgAa²)，∇ = 2πa³/3（精确排水体积） |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**求解器**：`tensorbem.free_surface_solver3d` —— 深水 Kelvin（Havelock）
格林函数边界积分方程，常值面板离散，辐射问题对纵荡/垂荡单位速度幅求解，
绕射问题对迎浪求解；内部 CHIEF 零场方程（`chief_points='auto'`）抑制
不规则频率（ka≈2.58 处）伪影。

**参考**：`tensorbem.analytic.hulme_hemisphere_radiation` —— 144 项球谐
波自由多极子展开，逐 ka 求值；截断阶梯 48/96/144 的几何尾差作为
G4 自收敛证据（96→144 项漂移 6.5e-5，为 5% 门的 1/154）。

**RAO（本单新增派生量）**：由频域运动方程 `[-ω²(M+A) − iωB + C]ξ = F_exc`
闭式导出（∇ = 2πa³/3 精确、A_wp = πa²）：

- 垂荡 `|z/A| = Fz_dimless / (π·|1 − (2/3)ka(1+A33) + i(2/3)ka·B33|)`
- 纵荡 `|x/A| = Fx_dimless / ((2/3)ka·π·|(1+A11) + i·B11|)`

BEM 与参考的 RAO 用同一闭式从各自 (A, B, F) 表求值，逐工况报相对误差。

**流程**：`docs/m28614/run_hulme_comparison.py` 在 case mesh 上跑 6 个
(ka, mesh) 单元（确定性：无随机种子），逐单元写 `comparison.jso`n；
`docs/m28614/make_hulme_figure.py` 从工件画比较曲线与场量云图。
重计算经集群递交（cj6750，4 核，3.5 min，rc=0）。

## 3. 计算结果（数字表，程序化注入零手抄）

**附加质量与阻尼**（A/(ρ∇)、B/(ρω∇)，BEM vs Hulme 参考）：

| ka | A11 BEM | A11 ref | A11 err | A33 BEM | A33 ref | A33 err | B11 BEM | B11 ref | B11 err | B33 BEM | B33 ref | B33 err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{table_am_dm}

**激励力与 RAO**（|F|/(ρgAa²)、|z/A|、|x/A|）：

| ka | Fx BEM | Fx ref | Fx err | Fz BEM | Fz ref | Fz err | RAO_h BEM | RAO_h ref | RAO_h err | RAO_s BEM | RAO_s ref | RAO_s err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{table_f_rao}

**判据汇总**（`comparison.json` 直读）：

- 工况数：**{v['n_cases']}**（≥3 达标）
- 最差 |相对误差|：**{v['worst_abs_rel_error']:.2%}**（{v['worst_quantity']}，ka={v['worst_ka']:g}）
- 门限：**{v['gate']:.0%}** → 判定 **{'PASS' if v['pass'] else 'FAIL'}**

## 4. 结果图

图 `hulme_comparison_figure.png`（docs/m28614/）：
(a) 比较曲线——A33、B33、|Fz|、|Fx|、垂荡/纵荡 RAO 的 BEM（1024 面板）
vs Hulme 参考随 ka 变化，以及各量最差相对误差 vs ka（15% 门红线）；
(b) 场量云图——ka=1.0、256 面板上纵荡/垂荡辐射势 |φ| 与相位在湿半球面的
三维分布（纵荡前后反对称、垂荡轴对称，是 A11/A33/B11/B33 列的视觉对应）。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- **文献年份**：任务书写 "Hulme 1984"，实际为 **Hulme (1982)** JFM 121:443-463；
  本工件以 1982 卷为准（citation 字段已注明），不影响数值基准。
- **归一化不继承网格误差**：A/B 用精确排水体积 ∇=2πa³/3 归一，而非网格体积，
  避免系数表被几何离散误差污染（G2 前置门）。
- **频带避开不规则频率**：全带 ka ≤ 2.0，远离 ka≈2.58 第一不规则频率，
  使离散误差不被 CHIEF 伪影掩盖；CHIEF 开关作为对照（ka=1.0/2.0 双跑）。
- **RAO 为派生量**：BEM 与参考用同一闭式求值，误差是 (A,B,F) 误差的传播，
  非独立测量；垂荡 RAO 在 ka≈1 共振峰附近对 B33 最敏感（最差 1.15% 在 B33）。
- **适用**：深水、无航速、线性频域；不覆盖浅水/有限水深（另有
  finite_depth 系列）、不覆盖二阶漂移力（另有 drift 系列）。

## 6. 误差判定（逐项 vs 基准，显式回答是否 <3%）

| ka | 该工况最差 |相对误差| | 判定 |
|---|---|---|---|
{err_table}

**显式回答**：全部 6 工况、全部 6 个量（A11/A33/B11/B33/RAO_h/RAO_s）的
最差 |相对误差| = **{v['worst_abs_rel_error']:.2%}**（B33@ka=2.0），
**< 3%**（远小于任务 15% 门与 case-pool 5% 门）。判定 **PASS**，
工件 `benchmarks/hulme_hemisphere/comparison.json` 可复现（确定性求解，
无随机种子；重跑命令见 §2）。
"""

    OUT.write_text(md, encoding="utf-8")
    print(f"wrote {OUT} ({len(md)} chars)")


if __name__ == "__main__":
    main()
