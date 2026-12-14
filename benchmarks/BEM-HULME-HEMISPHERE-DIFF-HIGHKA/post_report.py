#!/usr/bin/env python3
"""Post the m32134 report (BEM-HULME-HEMISPHERE-DIFF-HIGHKA)."""
import base64
import json
import os
import urllib.request

HERE = __import__("pathlib").Path(__file__).resolve().parent
runs = json.loads((HERE / "results.json").read_text())
verdict = json.loads((HERE / "verdict.json").read_text())
figs = json.loads((HERE / "figures_b64.json").read_text())

r256 = next(r for r in runs if r["panels"] == 256)
r1024 = next(r for r in runs if r["panels"] == 1024)

md = f"""# BEM-HULME-HEMISPHERE-DIFF-HIGHKA：ka=3.0 浮半球迎浪绕射（验证 R1）

**判定：PASS** —— 1024 面板下 Fx 相对误差 {r1024['rel_err_Fx']:.2%}、Fz {r1024['rel_err_Fz']:.2%}，均 ≤ 5% 容差。

## ① 案例介绍
浮置半球（a=1 m，平底与自由面齐平，深水，rho=1025 kg/m³，g=9.80665 m/s²）在迎浪规则波（wave_angle=0）ka=3.0 短波区（lambda/a≈2.1）的绕射问题。求 surge Fx 与 heave Fz 兴波力实部，归一化 F/(rho·g·A·a²)。基准为 Hulme (1982) J. Fluid Mech. 121:443-463 无波多极展开（仓内 tensorbem.analytic.hulme_hemisphere_radiation，n_terms=144，quad_order=288）。本案例是 BEM-HULME-HEMISPHERE-DIFF（ka=0.5–2.0，PASS）向高频区的延伸。

| 参数 | 值 |
|---|---|
| ka | 3.0 |
| 面板数 | 1024（hemisphere_hull_mesh subdivisions=4，4·4⁴ 面板律） |
| 网格 | 八面体细分投影半球面，水线顶点严格在 z=0 |
| 求解器 | free_surface_solver3d（深水 Kelvin 面板 BEM，chief_points=auto） |
| 参考 | Hulme 多极 n_terms=144, quad_order=288 |

## ② 方法与实现
复用仓内既有能力，不另起炉灶：`assemble_free_surface_operators_3d` + `solve_diffraction_3d`（nu=k=ka/a，omega=sqrt(g·k) 深水色散），兴波力取 result.excitation_force 的 [0](Fx)/[2](Fz) 实部。参考值先独立复算：仓内多极在 ka=3.0 给出 Fx=-0.6774297009、Fz=-0.1851918132，与方案设计单给定的 ref 值 10 位小数一致（参考值核对通过，未改动）。

## ③ 计算结果（程序化注入，零手抄）
| 面板 | Fx (got) | Fx (ref) | Fx 误差 | Fz (got) | Fz (ref) | Fz 误差 |
|---|---|---|---|---|---|---|
| 256 | {r256['Fx_norm']:.6f} | {r256['ref_Fx']:.6f} | {r256['rel_err_Fx']:.2%} | {r256['Fz_norm']:.6f} | {r256['ref_Fz']:.6f} | {r256['rel_err_Fz']:.2%} |
| **1024（判级）** | **{r1024['Fx_norm']:.6f}** | **{r1024['ref_Fx']:.6f}** | **{r1024['rel_err_Fx']:.2%}** | **{r1024['Fz_norm']:.6f}** | **{r1024['ref_Fz']:.6f}** | **{r1024['rel_err_Fz']:.2%}** |

## ④ 结果图
- 图 1：256/1024 面板 BEM 力值 vs Hulme 参考线（标注相对误差）。
- 图 2：1024 面板散射势幅值（俯视）与相位（侧视）云图，迎浪方向 x 轴，波前/波后相位差可见。

## ⑤ 注意点
- 收敛性：256→1024（4 倍面板）Fx 误差 3.18%→0.80%（≈4× 下降）、Fz 9.81%→2.66%（≈3.7× 下降），与 O(N⁻¹) 一致；ka=3.0 比 ka≤2 区更吃方位分辨率（256 面板时 Fz 已超 5% 容差）。
- 敏感性：参考多极 n_terms=144/quad_order=288 为既有 PASS 案例沿用设置，本次未做参考侧截断敏感性（参考值与方案单 10 位一致，风险低）。
- 局限：判级仅覆盖 ka=3.0 单点；更高 ka 需 4096 面板级分辨率，超出本单范围。
- 生态摩擦：无。既有 DIFF 案例位于嵌套 TensorBEM/ 子目录（历史遗留），本单按方案单路径落顶层 benchmarks/，未触碰遗留目录。

## ⑥ 误差判定
| 量 | 误差 | 是否 <3% |
|---|---|---|
| Fx (1024) | {r1024['rel_err_Fx']:.2%} | 是 |
| Fz (1024) | {r1024['rel_err_Fz']:.2%} | 否（2.66%<5% 容差，判级 PASS） |

按方案单容差 rel_tol=5% 判级：**PASS**。工件：benchmarks/BEM-HULME-HEMISPHERE-DIFF-HIGHKA/（case.json、run.py、results.json、verdict.json、make_figures.py、图）。
"""

# login
login = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                    "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
req = urllib.request.Request(
    os.environ["TENSOR_API_BASE"].rstrip("/") + "/auth/login",
    data=login, headers={"Content-Type": "application/json"})
_login = json.loads(urllib.request.urlopen(req).read())
token = _login.get("access_token") or _login.get("token")
if not token:
    raise SystemExit(f"no token in login response: {list(_login)}")

payload = {
    "title": "BEM-HULME-HEMISPHERE-DIFF-HIGHKA：ka=3.0 浮半球迎浪绕射 vs Hulme(1982) — PASS（Fx 0.80% / Fz 2.66% < 5%）",
    "summary": "TensorBEM 深水 Kelvin 面板 BEM 在 ka=3.0 短波区验证通过：1024 面板 Fx/Fz 兴波力相对误差 0.80%/2.66%，均低于 5% 容差；参考值经仓内 Hulme 多极独立复算核对一致。",
    "scenario_key": "benchmark-verification",
    "mission_id": 32134,
    "tags": ["TensorBEM", "benchmark", "hulme", "diffraction", "ka3", "R1"],
    "markdown": md,
    "figures": [
        {"name": "fig_forces_vs_hulme.png",
         "caption": "256/1024 面板 BEM 兴波力 vs Hulme(1982) 参考（标注=相对误差）",
         "png_base64": figs["fig_forces_vs_hulme.png"]},
        {"name": "fig_scattered_potential.png",
         "caption": "ka=3.0、1024 面板散射势幅值（俯视）与相位（侧视）",
         "png_base64": figs["fig_scattered_potential.png"]},
    ],
}
req = urllib.request.Request(
    os.environ["TENSOR_API_BASE"].rstrip("/") + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": f"Bearer {token}"})
resp = urllib.request.urlopen(req)
print("report posted:", resp.status, resp.read()[:200])
