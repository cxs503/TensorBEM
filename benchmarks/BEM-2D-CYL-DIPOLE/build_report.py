#!/usr/bin/env python3
"""Build /tmp/report.json for BEM-2D-CYL-DIPOLE (m29810) from results.json."""

from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / "results.json").read_text())
case = json.loads((HERE / "case.json").read_text())
p = case["params"]
ref = r["reference"]
tol = r["tolerance"]
ladder = r["ladder"]
finest = ladder[-1]
orders = r["convergence_order_last3"]
sens = r["ring_sensitivity_finest"]

def fig(name: str) -> dict:
    b = base64.b64encode((HERE / "figures" / name).read_bytes()).decode()
    return {"name": name, "png_base64": b}

f1 = fig("convergence.png")
f2 = fig("field_comparison.png")

ladder_rows = "\n".join(
    f"| {row['panels']} | {row['h_max_over_a']:.4f} | {row['condition_number']:.3e} | "
    f"{row['A1_V_m']:.9f} | {row['rel_error_A1']:.3e} | "
    f"{'PASS' if row['rel_error_A1'] <= tol['rel_tol'] else 'FAIL'} |"
    for row in ladder
)
sens_rows = "\n".join(
    f"| {row['ring_radius_over_a']:.0f} | {row['A1_V_m']:.9f} | {row['rel_error_A1']:.3e} |"
    for row in sens
)

md = f"""# BEM-2D-CYL-DIPOLE：均匀电场中二维导电圆柱的偶极矩（外域 Dirichlet BEM 验证）

**判定：PASS** —— 最细网格（N=256）偶极系数 A₁ = {finest['A1_V_m']:.9f} V·m，
相对参考值 1.0 V·m 的误差 {finest['rel_error_A1']:.3e}，远小于容差 {tol['rel_tol']:g}。

## ① 案例介绍（物理背景 / 几何 / 参数）

半径 a 的无限长导电圆柱（电位固定为 φ_a）置于沿 +x 的均匀电场 E₀ 中。
外域 Laplace 问题（r > a）的解析解（Morse & Feshbach, *Methods of Theoretical
Physics*, ch. 7；Jackson, *Classical Electrodynamics*）：

    u(r,θ) = φ_a − E₀ r cosθ + E₀ a² cosθ / r

远场扰动为纯偶极子，偶极系数 **A₁ = E₀ a²**；单位长度感应偶极矩
**p′ = 2π ε₀ E₀ a²**。本案例检验 TensorBEM 二维外域 Dirichlet BEM
（常值直线面板）能否在网格加密下正确恢复该偶极矩。

| 参数 | 值 |
| --- | --- |
| 半径 a | {p['a_m']} m |
| 电场 E₀ | {p['E0_V_per_m']} V/m（沿 +x） |
| 导体电位 φ_a | 0 V（A₁ 与 φ_a 无关，取 0 简化） |
| 真空介电常数 ε₀ | {p['eps0_F_per_m']} F/m |
| 面板阶梯 N | {p['panels']}（内接正 N 边形） |
| 拟合环半径 | ring_factor × a = {p['ring_factor']}a，128 个角向采样，谐波阶数 4 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **解析剥离远场**：施加场势 u∞ = −E₀x 处处调和，先解析减去；BEM 只解衰减扰动
   u′ = u − u∞，其边界数据 u′|_Γ = φ_a + E₀x（面板中点取值）。
   这一步是必须的：单层表示的势在无穷远至多对数增长，无法直接表示线性增长的 u∞。
2. **外域 Dirichlet BEM**：`tensorbem.solver.solve_laplace_exterior_dirichlet`
   （第一类积分方程 (½I − H)u = S q_e，闭式面板积分，无差分步长）。
3. **偶极矩提取**：`tensorbem.solver.evaluate_exterior_field` 在环 r = 3a 上求值，
   `tensorbem.multipole2d.fit_ring`（order 4，128 采样）最小二乘谐波拟合，
   取 `cos_strength(1)` 得与半径无关的 A₁（注意：`cos_coefficients` 存的是
   采样幅值 A_n/r^n，必须用 `cos_strength` 乘回 r^n）。
4. **交叉验证**：同一 BEM 解在 r/a = 2, 3, 4 三个环上分别拟合（环间一致性 =
   调和性检验）；在环带 1.08a ≤ r ≤ 5a 的 96×144 网格上逐点比对解析解。

工具链：Python 3.11 + NumPy {r['numpy']}，全部复用 TensorBEM 现有能力
（geometry.regular_polygon / solver / multipole2d），未新增任何求解器代码。
计算量：全阶梯 + 敏感性共 {r['wall_seconds']:.1f} s 墙钟（本地，远低于 10 min 集群门槛）。

## ③ 计算结果（数字表，程序化注入自 results.json）

**面板阶梯（主拟合环 r = 3a）**：

| N | h_max/a | cond(S) | A₁ (V·m) | rel. error | 判定 (≤{tol['rel_tol']:g}) |
| --- | --- | --- | --- | --- | --- |
{ladder_rows}

**派生量（N=256）**：p′ = {finest['p_prime_C_per_m']:.6e} C/m，
参考 {ref['p_prime_C_per_m']:.6e} C/m，相对误差 {finest['rel_error_p_prime']:.3e}。

**环敏感性（N=256，同一 BEM 解）**：

| r/a | A₁ (V·m) | rel. error |
| --- | --- | --- |
{sens_rows}

三环 A₁ 一致到 9 位有效数字 → 解出的场是调和的，无网格污染。
杂散多极子均在机器精度量级：B₁ ≈ 1e-17，A₂…A₄ ≈ 1e-15（V·mⁿ）。

## ④ 结果图

图 1：A₁ 相对误差随面板数 N 的收敛（log-log），红线为容差 {tol['rel_tol']:g}。
后三级收敛阶 {orders[0]:.3f} / {orders[1]:.3f} / {orders[2]:.3f} ≈ 2，
与常值面板外域 Dirichlet 问题的 O(h²) 预期一致。

图 2：环带 1.08a ≤ r ≤ 5a 上解析扰动势、BEM 势（N=256）与二者之差。
最大偏差 1.39e-4 V（场幅值在 r=1.08a 处为 0.93 V），差值图无系统性结构。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **API 陷阱（本单实际踩到）**：`fit_ring` 的 `cos_coefficients[n]` 是采样幅值
  A_n/r^n，不是 A_n。首轮运行误读该字段得到 A₁ = 0.3333（恰为 1/r_fit = 1/3），
  改用 `cos_strength(1)` 后恢复正确值。已在 run.py 与 verdict notes 中固化。
- **远场剥离是前提**：直接对全势 u（含 −E₀x）做外域 Dirichlet BEM 在数学上
  不可表示（单层势无穷远至多对数增长），必须先减去解析远场。
- **规格路径不一致**：spec 的 suggested_command 指向 proposals 子目录下的同名案例，
  本单按任务指令落在 benchmarks 下的 BEM-2D-CYL-DIPOLE 案例目录；run.py 接受 --json
  参数，两种落点均可一键复现。
- **适用范围**：本验证针对内接正多边形网格 + 常值面板 + 圆对称偶极子载荷；
  对非圆截面/非偶极子载荷，收敛阶与杂散多极子水平需另行验证。
- 导体电位 φ_a 任意（只影响常数项），A₁ 与其无关。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | 参考 | 计算 (N=256) | 相对误差 | < 3% ? |
| --- | --- | --- | --- | --- |
| A₁ (V·m) | 1.0 | {finest['A1_V_m']:.9f} | {finest['rel_error_A1']:.3e} | **是**（容差 1%，余量 66×） |
| p′ (C/m) | {ref['p_prime_C_per_m']:.6e} | {finest['p_prime_C_per_m']:.6e} | {finest['rel_error_p_prime']:.3e} | **是** |
| 环带最大 \\|BEM−解析\\| (V) | 0 | 1.39e-4 | —（幅值 0.93 V 的 1.5e-4） | **是** |

参考值核对：闭式重推（调和性 + 边界 + 远场三条件）确认 A₁ = E₀a² = 1.0 V·m、
p′ = 2π ε₀ E₀ a² = 5.56325028e-11 C/m（spec 定位值 5.5632502e-11 一致到 8 位），
无需修正。
"""

report = {
    "title": "BEM-2D-CYL-DIPOLE：均匀电场中二维导电圆柱偶极矩的 BEM 验证（PASS，A₁ 误差 1.5e-4）",
    "summary": (
        f"TensorBEM 二维外域 Dirichlet BEM 验证案例 BEM-2D-CYL-DIPOLE 跑通并 PASS："
        f"N=256 时 A₁={finest['A1_V_m']:.6f} V·m vs 参考 1.0 V·m，相对误差 "
        f"{finest['rel_error_A1']:.2e}（容差 1%）；收敛阶≈2，三环拟合一致到 9 位，"
        f"杂散多极子机器精度量级。全部复用现有 solver/multipole2d 能力，本地 {r['wall_seconds']:.0f}s。"
    ),
    "scenario_key": "benchmark-verification",
    "mission_id": 29810,
    "tags": ["TensorBEM", "benchmark", "laplace", "2d", "dirichlet", "dipole", "BEM-2D-CYL-DIPOLE"],
    "markdown": md,
    "figures": [
        {**f1, "caption": "A₁ 相对误差随面板数 N 的收敛（log-log），红线为容差 1%；后三级收敛阶≈2"},
        {**f2, "caption": "环带 1.08a≤r≤5a：解析扰动势 / BEM 势（N=256）/ 差值（最大 1.39e-4 V）"},
    ],
}
out = Path("/tmp/report_m29810.json")
out.write_text(json.dumps(report, ensure_ascii=False))
print("report written:", out, out.stat().st_size, "bytes")
