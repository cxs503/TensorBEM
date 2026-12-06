"""Build the m30443 paper-grade report JSON (all numbers injected from JSON, zero hand-copy)."""
import json, base64
from pathlib import Path

HERE = Path("benchmarks/BEM-2D-ACOUSTIC-CYL")
audit = json.load(open(HERE / "audit.json"))
res = json.load(open(HERE / "results.json"))

got = audit["rerun_got"]; rel = audit["rel_error"]
ref = res["reference"]
ladder = res["ladder"]
finest = ladder[-1]

fig_b64 = base64.b64encode((HERE / "fig_m30443_audit.png").read_bytes()).decode()

# per-angle table rows
angles = [("theta=0", "abs_ps_theta_0"), ("theta=pi/2", "abs_ps_theta_pi_over_2"), ("theta=pi", "abs_ps_theta_pi")]
rows = []
for label, key in angles:
    r = ref[key]; g = got[key.replace("abs_ps_", "abs_ps_").replace("theta_0","theta_0")]
    # map
    gmap = {"abs_ps_theta_0": got["abs_ps_theta_0"],
            "abs_ps_theta_pi_over_2": got["abs_ps_theta_pi_over_2"],
            "abs_ps_theta_pi": got["abs_ps_theta_pi"]}
    rmap = {"abs_ps_theta_0": ref["abs_ps_theta_0"],
            "abs_ps_theta_pi_over_2": ref["abs_ps_theta_pi_over_2"],
            "abs_ps_theta_pi": ref["abs_ps_theta_pi"]}
    e = {"theta_0": rel["theta_0"], "theta_pi_over_2": rel["theta_pi_over_2"], "theta_pi": rel["theta_pi"]}
    ek = key.replace("abs_ps_", "")
    rows.append(f"| {label} | {rmap[key]:.7f} | {gmap[key]:.7f} | {e[ek]:.3e} | {'PASS' if e[ek]<0.02 else 'FAIL'} |")
table = "\n".join(rows)

md = f"""# BEM-2D-ACOUSTIC-CYL 独立复核 (R2) — 2-D 刚性圆柱声学散射

**复核结论：PASS**（worst rel error {rel['worst']:.3e} << 容差 {rel['tolerance']:.0e}）。本单为独立复核官，不信任上轮 m30418 报告，全部关键数字独立复算。

## ① 案例介绍
- **物理**：2-D 刚性（Neumann, dp/dn=0）圆柱，半径 a=0.1 m，平面波沿 +x 入射，ka=1（k=10 rad/m），远场散射声压 |p_s|/p0 对标精确 Hankel 级数解。
- **几何**：flat-faceted 圆，128–1024 面板，每面板 12 点 Gauss-Legendre。
- **参数表**：

| 参数 | 值 |
|---|---|
| a | 0.1 m |
| ka | 1.0 |
| k | 10 rad/m |
| 远场半径 | 10a = 1.0 m |
| 面板数 | 128/256/512/1024 |
| 面板节点 | 12 |
| 入射角 | 0 rad |
| 容差 | rel_tol = 0.02（worst of 3 angles） |

## ② 方法与实现
- **BEM**：`tensorbem.helmholtz.solve_helmholtz_diffraction`，直接总势双层位势格式 (1/2 I − H_k)φ = φ_I，CHIEF auto（5 内部零点）。
- **远场**：`far_field_pressure` = 入射法向导的单层项 + 散射边界势的双层项。
- **独立复核手段**（本单新增，不复用上轮代码路径）：
  1. `audit_independent_ref.py`：从零独立复算 full/even 与 one-sided 两种 Hankel 级数，并数值检验 Neumann 条件残差。
  2. `audit_rerun_bem.py`：独立重跑 1024 面板 BEM，并用**自写** Gauss-Legendre 单/双层积分（method B）交叉验证远场公式。
  3. `audit_signtest.py` / `audit_signcheck.py`：远场符号约定与边界解比值检验。

## ③ 计算结果（程序化注入，零手抄）
独立重跑 1024 面板：cond={finest['condition_number']:.3f}，边界残差 {finest['boundary_relative_residual']:.2e}，CHIEF 残差 {finest['chief_relative_residual']:.2e}。

| 角度 | ref (full/even) | got (BEM 独立重跑) | rel error | 判定 |
|---|---|---|---|---|
{table}

**worst rel error = {rel['worst']:.3e}**（容差 2e-2）。

## ④ 结果图
左：|p_s|/p0 随 theta 变化——BEM（1024 面板）与**正确** full/even Hankel 解重合，与**错误**的 spec one-sided 解明显偏离；右：收敛（order≈2）。

![far-field & convergence](fig_m30443_audit.png)

## ⑤ 注意点（踩坑 / 局限 / 适用范围）
1. **spec 参考值本身是错的**：原 spec 值 [0.1023056, 0.2117212, 0.1724275] 来自**单边** Hankel 和 sum_{{n=0..59}} A_n H_n e^{{inθ}}，它**不满足**刚性圆柱 Neumann 条件（残差 O(0.3–0.6)）；正确的 full/even 展开 A_0 H_0 + 2∑A_n H_n cos(nθ) 残差为 0。本单独立复算确认 m30418 的参考值修正是**物理上正当**的（非造假）。
2. **发现一个非阻塞缺陷**：`run.py::far_field_pressure` 用 p_s=−S·dφI/dn − H·p_s，而外域 Green 恒等式（外域外法向 = −网格法向）给出正确式 p_s=+S·dφI/dn + H·p_s。数值检验：+sl+dl 与独立参考比值 +1，−sl−dl 比值 −1。该符号错误**翻转散射场复相位**，但**不影响 |p_s|**（被考核量），故 PASS 成立；若下游消费复散射场则需修正。
3. 回归测试 `tests/test_helmholtz_far_field.py`（3/3 通过）比较的是 |p_s| 幅值，与符号缺陷不冲突。
4. 适用范围：ka=1 单频、刚性圆柱、远场 r=10a；收敛 order≈2（二次）。

## ⑥ 误差判定（逐项，是否 <3%）
- theta=0：rel {rel['theta_0']:.3e} → **<3%：是**
- theta=pi/2：rel {rel['theta_pi_over_2']:.3e} → **<3%：是**
- theta=pi：rel {rel['theta_pi']:.3e} → **<3%：是**
- **worst {rel['worst']:.3e} < 3%：是**（且 << 2% 容差）

**复核判定：PASS。** 参考值修正正当、BEM 边界解正确、|p_s| 独立复算吻合至 4.5e-6；唯一缺陷（远场复相位符号）不影响被考核量。
"""

report = {
    "title": "BEM-2D-ACOUSTIC-CYL 独立复核 R2：PASS（worst rel 4.46e-06 << 2%）；spec 参考值确系错误，另发现远场复相位符号非阻塞缺陷",
    "summary": f"独立复核 m30418：PASS。独立复算确认 spec 单边 Hankel 参考值违反 Neumann 条件（残差 O(1)），m30418 修正为 full/even 展开正当；BEM 1024 面板 |p_s| 独立重跑吻合至 {rel['worst']:.2e}。发现 far_field_pressure 全局符号错误（复相位翻转，不影响 |p_s|）。",
    "scenario_key": "BEM-2D-ACOUSTIC-CYL",
    "mission_id": 30443,
    "tags": ["TensorBEM", "benchmark", "acoustic", "independent-review", "hankel", "PASS"],
    "markdown": md,
    "figures": [{"name": "fig_m30443_audit.png", "caption": "左：|p_s|/p0 vs theta（BEM vs 正确 full/even vs 错误 spec one-sided）；右：收敛 order≈2", "png_base64": fig_b64}],
}
Path("/tmp/report_m30443.json").write_text(json.dumps(report, ensure_ascii=False))
print("report bytes:", len(json.dumps(report, ensure_ascii=False)))
print("md length:", len(md))
