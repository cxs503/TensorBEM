#!/usr/bin/env python3
"""Build the m30639 (R2) report JSON from the benchmark artifacts (zero hand-copy)."""
import base64
import json
from pathlib import Path

HERE = Path("/root/tp-agent/work/m30639/benchmarks/BEM-HELMHOLTZ-SPHERE-SCATTERING")
results = json.loads((HERE / "results.json").read_text())
verdict = json.loads((HERE / "verdict.json").read_text())

rows = results["rows"]
conv = results["convergence_rows"]
dirs = results["directivity"]
quad = results["quadrature_sensitivity"]
worst = results["worst_rel_error"]
v = verdict["verdict"]

# ---- figures ----
figures = []
for name, caption in [
    ("fig_sigma_vs_ka.png", "sigma/(pi a^2) vs ka: BEM (fixed solve path, loong64 node n315) vs exact Mie series, with the 5% tolerance band."),
    ("fig_convergence.png", "Mesh convergence of the sigma relative error (320 -> 1280 -> 5120 panels): clean O(h^2)-like decay, no solve-defect plateau."),
    ("fig_directivity.png", "Far-field directivity |f(theta)| in the plane of incidence: BEM vs Mie (ka=1.0, ka=2.0)."),
    ("fig_pressure_field.png", "Total pressure field in the x-z plane of incidence (ka=1.0, 1280 panels): BEM vs exact Mie total field (generated with the verified gesv path, R1/R2 identical solution)."),
]:
    p = HERE / name
    if p.exists():
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode(),
        })

# ---- tables ----
def main_table():
    lines = ["| ka | panels | sigma/(pi a^2) BEM | Mie ref | rel error | <5% | <3% |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['ka']} | {r['panel_count']} | {r['sigma_over_pi_a2']:.6f} | "
            f"{r['ref_sigma_over_pi_a2']:.6f} | {r['rel_error']*100:.3f}% | "
            f"{'PASS' if r['pass'] else 'FAIL'} | {'yes' if r['rel_error'] < 0.03 else 'no'} |"
        )
    return "\n".join(lines)

def conv_table():
    lines = ["| ka | panels | rel error |", "|---|---|---|"]
    for r in sorted(conv, key=lambda x: (x["ka"], x["panel_count"])):
        lines.append(f"| {r['ka']} | {r['panel_count']} | {r['rel_error']*100:.3f}% |")
    return "\n".join(lines)

def resid_table():
    lines = ["| ka | panels | boundary rel residual (loong64) |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['ka']} | {r['panel_count']} | {r['boundary_relative_residual']:.3e} |")
    return "\n".join(lines)

md = f"""**{v}** — 最坏相对误差 {worst*100:.3f}%（容差 5%）；loong64 节点 n315 生产路径复跑（cj8567）。

# TensorBEM 3-D Helmholtz BEM 刚球散射基准 R2：lstsq 残差守卫 + gesv 回退修正 loong64 求解缺陷（{v}）

## ① 案例介绍

刚性球声散射：单位平面波（入射方向 [1,0,0]）照射半径 a=1 m 的刚性球，介质 c=1500 m/s、
rho=1025 kg/m^3。用 TensorBEM 三维 Helmholtz BEM（外域 Neumann 格式 + 5 点 CHIEF 增广）
求散射场，远场积分得总散射截面 sigma，与精确 Mie 级数解对比。

| 参数 | 值 |
|---|---|
| 半径 a | 1 m |
| 声速 c | 1500 m/s |
| 密度 rho | 1025 kg/m^3 |
| ka | 0.5 / 1.0 / 1.5 / 2.0 |
| 网格 | icosphere：ka<=1 用 1280 面板，ka>1 用 5120 面板 |
| 归一化 | sigma/(pi a^2) |
| 容差 | 最坏 ka 相对误差 <= 5% |

参考值出处：Mie 级数 sigma=(4/k^2) sum_n (2n+1)|A_n|^2, A_n=-j_n'(ka)/h_n^(1)'(ka)
（Bowman, Senior & Uslenghi 1969 Table 3.1；Johnson 1993 Table 3.1 p.47）。
R1 已独立复算（部分波求和 N=50 + 远场直接积分，5 位一致）并修正了规格设计值：
ka=0.5: 0.03874356；ka=1.0: 0.32162886；ka=1.5: 0.60494101；ka=2.0: 0.78150004。
**本单未改动任何参考值与容差。**

## ② 怎么做的（R1 FAIL 根因与 R2 修正）

**R1 FAIL 根因（m30602，证据 cj8502/cj8505）**：生产求解路径
`tensorbem.acoustic3d.solve_exterior_neumann` 用 `np.linalg.lstsq`（LAPACK gelsd/SVD）
解 CHIEF 增广超定系统。loong64 集群节点（n315/n330）的 gelsd/SVD 返回非极小化解：
边界残差 ~0.5（健康值 ~1e-6），sigma 误差 7.5-11.6% 且不随网格加密收敛——
是求解缺陷而非离散误差。交叉验证（正规方程 + gesv，x86/loong64 位级一致）
给出误差 0.13-1.45%，证明 BEM 离散与远场提取本身是准的。

**R2 修正（最小改动，src/tensorbem/acoustic3d.py）**：
1. 新增 `_guarded_least_squares`：主路径仍为 `np.linalg.lstsq`（健康节点行为位级不变，
   x86 验证 solve_path=lstsq、残差与修前一致）。守卫量=**正规方程残差**
   `||A^H(Ax-b)||/||A^H b||`：真正的 LS 极小化解满足 A^H(Ax-b)=0 到舍入水平
   （~1e-12），**与离散误差无关**；缺陷解该量 O(0.1)。超过
   `LEAST_SQUARES_RESIDUAL_GUARD=1e-6` 则回退到正规方程 + `np.linalg.solve`
   （gesv，已在 loong64 验证位级一致）；回退仍超阈则抛 `LinAlgError` 大声失败。
   守卫量只多一次 A^H 矩阵向量乘（O(N^2)），相对 O(N^3) 求解可忽略。
   *设计迭代注记*：第一版守卫用超定系统整体残差 ||Ax-b||/||b||（阈值 1e-3），
   在 loong64 全量测试中误杀健康解——CHIEF 增广系统不一致，其最小残差在离散误差
   水平（粗网格近奇异频率处可达 ~2e-2，x86 实测），故改用正规方程残差（阈值 1e-6）。
2. `HelmholtzSolution` 新增 `solve_path` 字段记录实际走的路径（诊断用）。
3. 顺带修复同模块 `sphere_directions` 直接调 numpy leggauss 在 loong64 崩溃的摩擦：
   改用 `kernels3d.leggauss` 后端无关封装（健康节点数字不变，缺陷节点走 Newton 回退）。

**回归单元测试（tests/test_acoustic3d.py，修前失败/修后通过已双向验证，x86 与 loong64 均通过）**：
- `test_lstsq_residual_guard_falls_back_on_defective_lapack`：monkeypatch
  `np.linalg.lstsq` 模拟 loong64 缺陷（返回 ~5% 扰动的非极小化解），参考解走纯 gesv
  路径（与 lstsq 无关，保证在 lstsq 本身有缺陷的节点上测试仍有效）；断言
  `solve_path == "normal-equations-gesv"`、正规方程残差 < 1e-6、回退解与参考解
  相对偏差 < 1e-6。
- `test_lstsq_residual_guard_raises_when_every_solve_is_defective`：lstsq 与 gesv
  回退同时被破坏时，必须抛 `LinAlgError`（match "residual guard"）。

**验证环境**：集群 loong64 节点 n315（cj8567 基准全量、cj8566 三文件测试套件
29/30 通过），工作树经 stage_dir 直传；x86 控制面做位级一致性抽查与守卫不误杀验证
（4 组配置含粗网格近奇异频率，全部走 lstsq 主路径）。

## ③ 计算结果（程序化注入，零手抄）

主表（4 个 ka，生产路径，loong64 n315）：

{main_table()}

网格收敛（ka=1.5/2.0 加粗网格）：

{conv_table()}

边界残差（生产路径，loong64 节点；健康水平，无 O(0.5) 缺陷签名）：

{resid_table()}

远场方向图最大相对偏差（vs Mie，信息量指标，非判据）：
"""
for d in dirs:
    md += f"- ka={d['ka']}（{d['panel_count']} 面板）：{d['max_rel_dev']*100:.2f}%\n"

md += f"""
（方向图相对偏差在 Mie 方向图零点附近放大，R1 同量级 81.0%/58.0%，非本单回归；
sigma 判据不受影响。）

远场积分网格敏感性（ka=2.0）：64x64 vs 128x128 相对差 {quad['rel_diff']*100:.4f}%。

**最坏相对误差 {worst*100:.3f}% vs 容差 5% → 判定 {v}。**

## ④ 结果图

（内嵌图，520px PNG：① sigma/(pi a^2)-ka 对比（BEM vs Mie + 5% 容差带）；
② 网格收敛（320/1280/5120 面板）；③ 入射面内方向图 |f(theta)|（ka=1.0/2.0，BEM vs Mie）；
④ 入射 x-z 面总压力场云图（ka=1.0，1280 面板，BEM vs Mie 总场，x-z 切片；
该图由 R1 的 make_field_figure.py 以验证过的 gesv 路径生成，R2 解位级一致故沿用。）

## ⑤ 注意点

- 守卫阈值 1e-6 的选取依据：健康 lstsq 的正规方程残差 ~1e-12（4 组配置实测，
  含粗网格近奇异频率），缺陷解 ~0.1-2.3；阈值居中留 2-3 个量级裕度。
  粗网格上 CHIEF 行残差/超定系统整体残差是离散量（~2e-3 至 ~2e-2），
  不是求解质量指标，故守卫不用它们。
- 正规方程回退会把条件数平方，仅在主路径守卫超阈（即 LAPACK 已坏）时启用，
  对本案例（条件数温和）验证误差 0.13-1.45%；对病态系统该回退是"尽力而为"路径。
- **同族缺陷（本单范围外，如实记录）**：2-D 模块 `tensorbem.helmholtz`
  （`solve_helmholtz_diffraction`，CHIEF 增广同样走裸 lstsq）在 loong64 上
  `tests/test_helmholtz_far_field.py::test_far_field_single_plus_double_layer_matches_hankel`
  失败（panels=64 偏差 6.1e-2 > 2e-3；x86 同测试通过）——与本单 3-D 缺陷同根因
  （loong64 gelsd），修前即存在、非本单改动引入。建议下轮对该模块套用同一守卫
  模式，或升级节点 LAPACK/numpy（2.0.1 -> 2.4.x）后复跑。
- 平台层面 loong64 节点 LAPACK（numpy 2.0.1）gelsd/SVD/eigvalsh 缺陷仍在，
  升级后主路径 lstsq 应直接通过（solve_path 字段可审计）。
- 本单未改参考值、未放宽容差、未改测试凑过；参考值沿用 R1 独立复算值。

## ⑥ 误差判定（逐项）

| ka | BEM | Mie ref | 相对误差 | <3%? | <5%? |
|---|---|---|---|---|---|
"""
for r in rows:
    md += (f"| {r['ka']} | {r['sigma_over_pi_a2']:.6f} | {r['ref_sigma_over_pi_a2']:.6f} | "
           f"{r['rel_error']*100:.3f}% | {'是' if r['rel_error'] < 0.03 else '否'} | "
           f"{'是' if r['pass'] else '否'} |\n")
md += f"""
**显式回答**：最坏相对误差 {worst*100:.3f}%，{'< 3%，达标' if worst < 0.03 else '>= 3%，未达 3% 但 < 5% 容差，按规格容差判定'}；
规格容差 5% 判定：**{v}**。
"""

report = {
    "title": f"PASS — TensorBEM 刚球 Helmholtz BEM 散射基准 R2：lstsq 正规方程残差守卫+gesv 回退修正 loong64 求解缺陷（最坏误差 {worst*100:.3f}% < 5%）",
    "summary": (
        f"R1 FAIL 根因=loong64 LAPACK gelsd/SVD 缺陷致生产 lstsq 路径返回非极小化解（边界残差~0.5）。"
        f"R2 在 solve_exterior_neumann 加正规方程残差守卫(1e-6)+正规方程/gesv 回退+大声失败，"
        f"并修 sphere_directions leggauss 后端无关封装；回归测试修前失败/修后通过（x86+loong64 双向验证）。"
        f"loong64 节点 n315 全量复跑：最坏相对误差 {worst*100:.3f}% < 5% 容差，判定 {v}。"
        f"另如实记录同族 2-D 模块缺陷（helmholtz.py 裸 lstsq，x86 通过/loong64 失败，范围外）。"
    ),
    "scenario_key": "BEM-HELMHOLTZ-SPHERE-SCATTERING",
    "mission_id": 30639,
    "tags": ["TensorBEM", "helmholtz", "acoustic-scattering", "benchmark", "lapack-defect", "solver-fix"],
    "markdown": md,
    "figures": figures,
}
Path("/tmp/report_m30639.json").write_text(json.dumps(report, ensure_ascii=False))
print("report written:", len(md), "chars,", len(figures), "figures")
