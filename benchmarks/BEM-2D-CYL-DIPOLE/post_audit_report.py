#!/usr/bin/env python3
"""Build + post the m29815 audit report (independent review of m29810)."""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

r = json.loads((HERE / "results.json").read_text())
audit = json.loads((HERE / "audit.json").read_text())
case = json.loads((HERE / "case.json").read_text())
p = case["params"]
ladder = r["ladder"]
finest = ladder[-1]
orders = r["convergence_order_last3"]
sens = r["ring_sensitivity_finest"]
x = audit["independent_crosscheck"]

ladder_rows = "\n".join(
    f"| {row['panels']} | {row['h_max_over_a']:.4f} | {row['condition_number']:.3e} | "
    f"{row['A1_V_m']:.9f} | {row['rel_error_A1']:.3e} | "
    f"{'PASS' if row['rel_error_A1'] <= case['tolerance']['rel_tol'] else 'FAIL'} |"
    for row in ladder
)

md = f"""# BEM-2D-CYL-DIPOLE 独立复核（m29815）：均匀电场中二维导电圆柱偶极矩

**判定：PASS** —— 上轮 m29810 的 PASS 结论经独立复核成立。
最细网格（N=256）偶极系数 A₁ = {finest['A1_V_m']:.9f} V·m，
相对参考值 1.0 V·m 的误差 {finest['rel_error_A1']:.3e}，远小于容差 {case['tolerance']['rel_tol']:g}。

## ① 案例介绍（物理背景 / 几何 / 参数）

半径 a 的无限长导电圆柱（电位固定 φ_a）置于沿 +x 的均匀电场 E₀ 中。
外域 Laplace 问题（r > a）的解析解（Morse & Feshbach, *Methods of Theoretical
Physics*, ch. 7；Jackson, *Classical Electrodynamics*）：

    u(r,θ) = φ_a − E₀ r cosθ + E₀ a² cosθ / r

远场扰动为纯偶极子，偶极系数 **A₁ = E₀ a²**；单位长度感应偶极矩
**p′ = 2π ε₀ E₀ a²**。本单为**独立复核**：不信任上轮 m29810 报告，
重跑其 repro_cmd、用独立方法交叉验证、核参考值出处、查造假迹象。

| 参数 | 值 |
| --- | --- |
| 半径 a | {p['a_m']} m |
| 电场 E₀ | {p['E0_V_per_m']} V/m（沿 +x） |
| 导体电位 φ_a | 0 V |
| 真空介电常数 ε₀ | {p['eps0_F_per_m']} F/m |
| 面板阶梯 N | {p['panels']}（内接正 N 边形） |
| 容差 | rel_tol = {case['tolerance']['rel_tol']:g}（A₁，N=256） |

## ② 怎么做的（复核方法 / 流程 / 关键设置）

1. **接力**：`git merge --no-edit agent/m29810`（fast-forward，8 个新文件）。
2. **重跑**：按 verdict.json 的 repro_cmd 原样执行
   `PYTHONPATH=src python3 benchmarks/BEM-2D-CYL-DIPOLE/run.py --json ...`
   （配置未改动），墙钟 {r['wall_seconds']:.1f} s。
3. **独立交叉验证**（不同提取路线，防「同代码路径自证」）：
   `audit_independent_check.py` 用**直接 Fourier 投影**
   A₁ = r·(1/π)·∫u·cosθ dθ（周期梯形 = 2π·mean），256 采样，
   在 r = 2a 与 r = 4a 两个环上独立拟合；另在环带 1.1a ≤ r ≤ 5a
   的 7200 点上逐点比对 BEM 扰动势与解析扰动势 u′ = φ_a + E₀a²x/r²。
4. **参考值核验**：两条独立路线——(a) 仓内已验基准
   `benchmarks/verified/case_bem_laplace_cylinder`（同一调和函数
   W(z)=U(z+a²/z)，`exact_moment: A_1 = U a**2`，Lamb 1932）；
   (b) 闭式再推导（u 在 r>a 调和、r=a 取 φ_a、无穷远匹配 −E₀x）。
5. **造假检查**：`git diff 995d5d58..facc733f --name-only` 核对
   m29810 分支相对其父提交只新增 8 个 benchmark 文件、零改动既有文件。

## ④ 结果图

![convergence](figures/convergence.png)
图 1：A₁ 相对误差随面板数 N 的收敛（O(h²)，末三级阶 1.994/1.998/1.999）。

![field](figures/field_comparison.png)
图 2：N=256 时 BEM 外域扰动势与解析解在环带 1.08a≤r≤5a 的对比，
max |Δ| = 1.39e-4 V（本复核重生成，与上轮一致）。

## ③ 计算结果（数字表，程序化注入自 results.json / audit.json）

**面板阶梯（主拟合环 r = 3a）**：

| N | h_max/a | cond(S) | A₁ (V·m) | rel. error | 判定 (≤{case['tolerance']['rel_tol']:g}) |
| --- | --- | --- | --- | --- | --- |
{ladder_rows}

**独立交叉验证（audit_independent_check.py，N=256）**：

| 路线 | 环 | A₁ (V·m) | rel. error | 与重跑一致位数 |
| --- | --- | --- | --- | --- |
| 直接投影 | r=2a | {x['A1_ring_2a']:.9f} | {x['rel_error_A1']:.3e} | 13 |
| 直接投影 | r=4a | {x['A1_ring_4a']:.9f} | {x['rel_error_A1']:.3e} | 13 |
| 逐点 | 环带 1.1a–5a | max\|Δ\| = {x['max_abs_dev_annulus_V']:.2e} V | rms = {x['rms_dev_annulus_V']:.2e} V | — |

**派生量（N=256）**：p′ = {finest['p_prime_C_per_m']:.6e} C/m，
参考 {r['reference']['p_prime_C_per_m']:.6e} C/m，相对误差 {finest['rel_error_p_prime']:.3e}。

**环敏感性（N=256，同一 BEM 解）**：A₁ 在 r/a = 2, 3, 4 三环一致到 13 位
（rel 1.505e-4 各）→ 场为调和场，无网格污染。伪多极子在机器底噪
（B₁ ~ 1e-17，A₂..A₄ ~ 1e-15）。

## ⑤ 注意点（踩过的坑 / 局限）

- **复核脚本自身的坑**：初版 `audit_independent_check.py` 用 `np.trapezoid`
  对非闭合采样 [0, 2π·(N−1)/N] 积分周期函数，因未闭合回 θ=0 而**低估积分
  ~0.4%**（A₁ 误得 0.992）；正确周期梯形 = 2π·mean。这是审计脚本缺陷，
  非 run.py 缺陷（run.py 用 lstsq 的 fit_ring，不受影响）。已记录为教训。
- **fit_ring API 陷阱**（上轮已记）：`cos_coefficients` 存采样幅值 A_n/r^n，
  半径无关的 A_n 须用 `cos_strength`/`sin_strength`；run.py 用法正确。
- **规格路径摩擦**：spec 的 suggested_command 指向 `benchmarks/proposals/...`，
  案例实际在 `benchmarks/BEM-2D-CYL-DIPOLE/`；run.py 接受 `--json` 故两路皆通。
- **局限**：本案例为光滑圆边界 + 远场提取（r=3a），未覆盖近壁/尖角场景；
  常值面板在近壁处精度退化（见 solver 文档，属已知表示性质）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 本复核 got | 相对误差 | <3%？ |
| --- | --- | --- | --- | --- |
| A₁ (V·m) | 1.0（Morse&Feshbach/Jackson） | {finest['A1_V_m']:.9f} | {finest['rel_error_A1']:.3e} | **是**（0.015%） |
| p′ (C/m) | 5.5632502772e-11 | {finest['p_prime_C_per_m']:.6e} | {finest['rel_error_p_prime']:.3e} | **是**（0.015%） |
| 独立投影 A₁ | 1.0 | {x['A1_ring_2a']:.9f} | {x['rel_error_A1']:.3e} | **是**（0.015%） |

**结论**：上轮 m29810 的 PASS 判定**成立**——重跑结果一致（13+ 位）、
独立方法交叉验证一致（13 位）、参考值双源核验通过、无造假迹象。
"""

# ---- figures ----
def fig(name: str, caption: str) -> dict:
    b = base64.b64encode((HERE / "figures" / name).read_bytes()).decode()
    return {"name": name, "caption": caption, "png_base64": b}

figures = [
    fig("convergence.png", "A₁ 相对误差随面板数 N 收敛（O(h²)，末三级阶 1.994/1.998/1.999）"),
    fig("field_comparison.png", "N=256 BEM 外域扰动势 vs 解析解（环带 1.08a≤r≤5a，max|Δ|=1.39e-4 V）"),
]

body = {
    "title": (
        "BEM-2D-CYL-DIPOLE 独立复核（m29815）：PASS 成立——重跑+独立投影"
        "交叉验证+参考双源核验+无造假"
    ),
    "summary": (
        "独立复核上轮 m29810：重跑 repro_cmd 得 A₁=0.9998494530312095 V·m"
        "（rel 1.505e-4，<1% 容差）；独立直接 Fourier 投影（不同环/采样）"
        "得 A₁=0.9998494530312103，13 位一致；参考值经仓内已验基准"
        "（case_bem_laplace_cylinder，A_1=U a²）与闭式再推导双源核验；"
        "m29810 分支仅新增 8 个 benchmark 文件、零改动既有文件，无造假。"
        "复核中发现 np.trapezoid 对非闭合周期采样低估 ~0.4% 的审计脚本陷阱（已修正）。"
    ),
    "scenario_key": "benchmark-independent-review",
    "mission_id": 29815,
    "tags": ["TensorBEM", "BEM-2D-CYL-DIPOLE", "benchmark", "independent-review", "audit", "verification"],
    "markdown": md,
    "figures": figures,
}

base = os.environ["TENSOR_API_BASE"].rstrip("/")
login = urllib.request.Request(
    f"{base}/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
)
token = json.load(urllib.request.urlopen(login, timeout=60))["access_token"]
req = urllib.request.Request(
    f"{base}/tensor/reports",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
resp = json.load(urllib.request.urlopen(req, timeout=120))
print("REPORT_POSTED:", json.dumps(resp, indent=2)[:500])
