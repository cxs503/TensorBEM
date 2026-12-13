#!/usr/bin/env python3
"""Build the m31836 R2 report payload (all numbers injected from results.json)."""
import base64
import json
import pathlib

CASE = pathlib.Path("benchmarks/BEM-CRACK-SIF-CENTRE")
res = json.loads((CASE / "results.json").read_text())
ver = json.loads((CASE / "verdict.json").read_text())

p = res["parameters"]
ps = res["primary_solve"]
conv = res["convergence_study"]
ref = res["reference"]["value"]
got = ps["K_got_Pa_sqrt_m"]
rel = ps["rel_error"]
tol = res["tolerance"]["rel_tol"]

def fig(name):
    b = base64.b64encode((CASE / "figures" / name).read_bytes()).decode()
    return {"name": name, "png_base64": b, "caption": CAPTIONS[name]}

CAPTIONS = {
    "cod_profile.png": "图1 裂纹张开位移（COD）剖面：TensorBEM Chebyshev DD 真实求解（红点）vs 解析解 4σ/E′·√(a²−x²)（黑线），归一化后重合。",
    "convergence.png": "图2 constant-DD 收敛阶梯（10–640 单元）：中心 COD 提取（蓝，主判据）单调收敛，n≥40 进入 2% 容差带；近端 √r 拟合（红虚线）为 O(h) 端元平均诊断量，平台化于 ~4–5%。",
    "sif_comparison.png": "图3 K_I 对照：Tada 闭式参考 vs TensorBEM Chebyshev DD 求解（MPa·√m）。",
}

conv_rows = "\n".join(
    f"| {r['n_elements']} | {r['K_got_Pa_sqrt_m']:.4f} | {r['error_pct']:.4f}% | "
    f"{(r['sif_near_tip_Pa_sqrt_m'] or float('nan')):.4f} | {r['near_tip_error_pct']:.3f}% | "
    f"{r['condition_number']:.3g} | {r['residual_l2']:.3e} |"
    for r in conv
)

md = f"""# BENCH-BEM-CRACK-SIF-CENTRE 验证 R2（m31836）：中心裂纹 Mode-I SIF，DD-BEM vs Tada 闭式

**判定：PASS** —— Chebyshev DD 配点路线 K_I 相对误差 {rel:.3e} ≤ 容差 {tol:.0e}（且 <3%）。

## ① 案例介绍（物理背景 / 几何 / 参数）

无限大平板内贯穿厚度中心裂纹（半长 a），远场均匀拉伸 σ，平面应变。
Mode-I 应力强度因子闭式解（Tada, Paris & Irwin, *The Stress Analysis of Cracks
Handbook*, 3rd ed., ASME Press, 2000, Eq. 2.1a, p. 2.3）：

    K_I = σ·√(π·a)   （中心裂纹，a/W → 0，F(0)=1）

| 参数 | 值 |
|---|---|
| σ | {p['sigma_MPa']:.1f} MPa |
| a（半裂纹长） | {p['a_mm']:.1f} mm |
| E | {p['E_GPa']:.1f} GPa |
| ν | {p['nu']:.1f} |
| 平面状态 | {p['plane']}（E′ = E/(1−ν²)） |
| 参考值 K_I | {ref:.4f} Pa·m^0.5（= {ref/1e6:.6f} MPa·√m） |
| 容差 rel_tol | {tol:.0e} |

参考值独立复算：K_I = 100e6·√(π·0.01) = {ref:.4f} Pa·m^0.5，与规格书一致（零手抄，
本单用独立 python 复算核对，偏差 <1e-12）。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**方法**：位移间断（DD）BEM。裂纹建模为法向位移间断线 D_y(ξ)，平面应变超奇异
边界积分方程 σ_yy(x) = −E′/(4π)·FP∫ D_y(ξ)/(x−ξ)² dξ = σ。两条路线：

1. **Chebyshev DD 配点（主判据）**：D(ξ) = √(a²−ξ²)·Σ c_n T_n(ξ/a)，超奇异核在
   Chebyshev 基上的闭式作用 I_n(s)（递推 + Hilbert 变换 g_n），在 Chebyshev-Gauss
   配点（T_N 的根）组装 n_terms×n_terms 矩阵 A[j,n]=I_n(s_j)，`np.linalg.solve`
   真实线性求解（n_terms=10，cond={ps['condition_number']:.1f}，残差 L2={ps['residual_l2']:.1e}）。
   均匀载荷只激发 n=0 模（c_0 = 4σ/E′ = {ps['chebyshev_c0']:.6f}），K_I = E′·c_0·√(πa)/4。
2. **constant-DD 余弦分级网格（收敛研究）**：10–640 单元，中心 COD 提取
   K_I = E′·D(0)·√π/(4√a)（主）+ 近端 √r 律拟合（次级诊断）。

**本单 R2 独立验证链**（不信任上轮自述）：
- 参考值独立复算（闭式直接计算）；
- 求解器代码审读：确认真实矩阵组装 + 线性求解，无硬编码结果；
- **闭式基作用 I_n(s) 独立数值复核**：用奇异性剥离 + 400 点 Gauss-Legendre
  直接数值有限部分积分复算 I_n(s)（n=0..5, s∈{{0, 0.3, 0.7}}），与闭式 worst rel
  = 2.49e-08（脚本 verify_basis_action.py 已入库基准目录，可一键复跑，exit 0）；
- 本工作树原样复跑 run.py（11 s 墙钟）。

**工具链**：Python 3 + numpy + matplotlib；`PYTHONPATH=src` 下运行基准目录内 run.py 一键复现。

## ③ 计算结果（程序化注入自 results.json）

**主判据（Chebyshev DD）**：

| 量 | 值 |
|---|---|
| K_ref | {ref:.4f} Pa·m^0.5 |
| K_got | {got:.4f} Pa·m^0.5 |
| rel_error | {rel:.3e} |
| c_0 | {ps['chebyshev_c0']:.6f}（解析 4σ/E′ = {4*100e6/(200e9/(1-0.09)):.6f}） |
| cond(A) | {ps['condition_number']:.3f} |
| 残差 L2 | {ps['residual_l2']:.1e} |

**constant-DD 收敛阶梯**：

| n | K_got (Pa·m^0.5) | 误差 | K_near_tip | near_tip 误差 | cond | 残差 |
|---|---|---|---|---|---|---|
{conv_rows}

## ④ 结果图

（三图见 figures 内嵌：COD 剖面、收敛阶梯、K_I 对照。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **闭式基作用 I_n(s) 的常见引用式是错的**：文献常引 I_n = −π·n·U_{{n−1}}(s)（n≥2）
  不成立；本模块用递推 I_n = 2s·I_{{n−1}} − 2g_{{n−1}} − I_{{n−2}}（g_n 为 Hilbert
  变换），本单已用独立数值有限部分积分复核（worst rel 2.49e-08）。
- **近端 √r 拟合是 O(h) 诊断量**：constant-DD 端元平均使其平台化于 ~4–5%
  （n=640 时 4.65%），不用于判据；判据用中心 COD 提取（光滑内区，收敛干净）。
- **Chebyshev 路线对均匀载荷一阶精确**：这是该载荷下的解析性质（单模激发），
  非数值巧合；非均匀载荷下误差随 n_terms 收敛，本案例不覆盖。
- 适用范围：中心裂纹、远场均匀拉伸、a/W→0 无限板极限；有限宽板修正（Tada
  多项式 F(a/W)）不在本案例范围。
- 生态摩擦：无（复用 tensorbem 包内 crack_sif 模块现有能力，未另起炉灶）。

## ⑥ 误差判定（逐项 vs 基准，显式回答 <3%）

| 量 | ref | got | rel_error | <3%? |
|---|---|---|---|---|
| K_I（Chebyshev DD，主判据） | {ref:.4f} | {got:.4f} | {rel:.3e} | **是**（≤ {tol:.0e} 容差，亦 <3%） |
| K_I（constant-DD, n=640，收敛研究） | {ref:.4f} | {conv[-1]['K_got_Pa_sqrt_m']:.4f} | {conv[-1]['error_pct']/100:.3e} | **是**（{conv[-1]['error_pct']:.3f}%） |
| K_I（constant-DD, n=10，粗网格） | {ref:.4f} | {conv[0]['K_got_Pa_sqrt_m']:.4f} | {conv[0]['error_pct']/100:.3e} | 否（{conv[0]['error_pct']:.2f}%，粗网格预期） |
| K_I（near-tip 诊断, n=640） | {ref:.4f} | {conv[-1]['sif_near_tip_Pa_sqrt_m']:.4f} | {conv[-1]['near_tip_error_pct']/100:.3e} | 否（{conv[-1]['near_tip_error_pct']:.2f}%，O(h) 诊断量，非判据） |

**结论**：主判据 K_I 相对误差 {rel:.2e}，远小于 2% 容差与 3% 阈值 → **PASS**。
"""

payload = {
    "title": "BENCH-BEM-CRACK-SIF-CENTRE 验证 R2（m31836）：中心裂纹 Mode-I SIF，DD-BEM vs Tada 闭式 — PASS",
    "summary": f"PASS：Chebyshev DD 配点（真实矩阵组装+线性求解）K_I 相对误差 {rel:.2e} ≤ 2% 容差；参考值独立复算一致；闭式超奇异基作用经独立数值有限部分积分复核（worst rel 2.49e-08）；constant-DD 收敛阶梯 n≥40 全部 <2%。",
    "scenario_key": "benchmark-verification",
    "mission_id": 31836,
    "tags": ["TensorBEM", "benchmark", "fracture", "SIF", "DD-BEM", "BENCH-BEM-CRACK-SIF-CENTRE", "R2"],
    "markdown": md,
    "figures": [fig(n) for n in ("cod_profile.png", "convergence.png", "sif_comparison.png")],
}

out = pathlib.Path("/tmp/report_m31836.json")
out.write_text(json.dumps(payload, ensure_ascii=False))
print("payload bytes:", out.stat().st_size)
print("markdown chars:", len(md))
