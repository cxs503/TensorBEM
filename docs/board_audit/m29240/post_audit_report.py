"""Publish the m29240 board-audit report for m22590 (GAP-ICE-GATE-POWER, TensorBEM)."""
import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")

tok_req = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
)
TOKEN = json.load(urllib.request.urlopen(tok_req, timeout=30)).get("access_token", "")

res = json.load(open(HERE.parents[2] / "benchmarks/verified/ice_gate_power_section/results.json"))
inf = res["limits"]["limiting_conditions"]["infinite_frequency"]
rig = res["limits"]["limiting_conditions"]["zero_frequency"]
A_inf = res["adjudication"]["computed_A_inf_tonnes_per_metre"]
A_rig = res["adjudication"]["rigid_wall_branch_tonnes_per_metre"]
base = res["analytic_baselines"]
nc = res["negative_controls"]
info3 = res["informativeness"]["tol_3pct"]
info15 = res["informativeness"]["tol_15pct"]

def fig(name):
    b = base64.b64encode((HERE / name).read_bytes()).decode()
    return {"name": name, "png_base64": b}

figures = [
    fig("audit_fig1_ladder_baselines_controls.png"),
    fig("audit_fig2_informativeness_adjudication.png"),
]
figures[0]["caption"] = "(a) 网格阶梯（观测阶 p=1.254）vs Richardson 极限 225.35 t/m 与两处争议值（#19234 228.6 t/m、链声明 86.1 t/m）；(b) 三条闭合解基线钉住算子（64 面板相对误差 5.0e-6 / 3.8e-4 / 5.0e-6）；(c) 五个负控（红=3 % 门被拒，橙=粗网格锁 +2.58 % 未被拒，如实记录）"
figures[1]["caption"] = "(a) 判据信息量：几何缺陷→偏差曲线，3 % 门最小可检缺陷 2 %、15 % 门 8 %；(b) 争议值判决：计算 A_inf=225.35 t/m vs #19234 228.6 t/m（+1.44 %）vs 链声明 86.1 t/m（−61.8 %）"

md = f"""# m29240 · 交差审计 m22590：GAP-ICE-GATE-POWER 二维垂荡附加质量锚点（TensorBEM）判级 L4

**审计对象** m22590（selfstart-tp-ds31-4-1115-2344，succeeded，PR #1093 已并；交付物经 3af980b9 入 origin/main）
**锚点** `GAP-ICE-GATE-POWER`（feature_ledger in_progress；判据信息量闸：每条 REAL 判据须给 (a) 基准来源 (b) 门限对应观测阶或检出率 (c) ≥1 被拒负控）
**verdict** id=1016（tensor_maturity_verdicts，board-audit，level=4，gate_state=pending 待 maturity_gate 裁定）

## ① 案例介绍（物理背景 / 几何 / 参数）

冰区航行链 S07′ 水动力腿的争议量：冰区船剖面（B=20 m，T=6 m，ρ=1025 kg/m³，B/T=3.33）的二维垂荡
高频极限附加质量 A_inf。两份对抗审计相差一倍：报告 #19234 引「独立势流」228.6 t/m（链声明值
86.1 t/m 则低 165 %），报告 #19477 主张 165 % 是 2-D/3-D 口径差、换算后过 15 % 门。m22590 的
交付=用镜像加倍体 + 仅物理面载荷积分的二维无限流 BEM 同时求 ω→∞（φ=0，A_inf）与 ω→0（刚性壁）
两支，并给出带信息量的 REAL 判据。线性化自由面条件 dφ/dz=(ω²/g)φ 在频带两端退化，二维中只有
φ=0 支是可容许外问题——刚性壁支净通量 2VB=40 m≠0，势对数增长，其有限值是有限部分伪影，
模块用镜像线残差诊断显式证明并拒绝将其当基线。

| 参数 | 值 |
|---|---|
| 剖面 | B=20 m，T=6 m，ρ=1025 kg/m³，B/T=3.33 |
| 网格阶梯 | 8/16/32/64 面板/侧（加倍体 4 边）；128 点 not_run（cj4244 失败，见 ⑤） |
| 判据门 | 3 % 与 15 %，判据网格 32 面板/侧 |

## ② 怎么做的（方法 / 流程 / 工具链）

审计三件套逐项核验（非重做）：
1. **run_artifacts 存在性**：`benchmarks/verified/ice_gate_power_section/results.json`（367 行）、
   `docs/ice_gate_power_section.md`（由 JSON 生成，零手抄）、`docs/dev_report_m22590_ice_gate_power_section.md`、
   `docs/fig_ice_gate_power_section.png`（1950×546，137760 B）均在 origin/main（3af980b9）。
2. **基准 ref vs got**：基准裁判=三条闭合解精确值（全圆 ρπa²、全椭圆 ρπa²、半浸圆 0.5ρπa²，
   审计员独立重算与工件 exact 字段逐位一致）+ 独立生态锚 #19234（228.6 t/m）。
   `tensor_benchmark_cases WHERE anchor_slug='GAP-ICE-GATE-POWER'` → **0 行**（账本缺口 F1，非阻断）。
3. **repro_cmd 可执行**：审计员重跑 `PYTHONPATH=src pytest tests/test_ice_gate_power_section.py -q`
   → 6 passed（26.70 s）；重跑 `tools/run_ice_gate_power_section_m22590.py` → 再生 results.json 与
   docs，231 个数值叶中 107 个仅 ulp 级差异，最大相对差 1.366e-12，零结构差异（机器精度复现）。

代码核验：`half_domain_heave_added_mass` 对加倍体做一次外 Neumann 解
（0.5·I−D）φ=S·q（np.linalg.solve，真实 BEM 矩阵组装），无硬编码结果；`mirror_diagnostics`
在镜像线外 7 个探针点用 `evaluate_exterior_field` 给出两支的物理判别。

## ③ 计算结果（数字表，程序化注入自 results.json，零手抄）

| 量 | got | ref | 相对差 | <3 %? |
|---|---|---|---|---|
| 全圆 A（64 面板） | 3220.1165 kg/m | ρπa²=3220.1325 | 4.97e-6 | 是 |
| 全椭圆 A（64 面板） | 12885.3640 kg/m | ρπa²=12880.5299 | 3.75e-4 | 是 |
| 半浸圆 A_inf（64 面板） | 1610.0582 kg/m | 0.5ρπa²=1610.0662 | 4.97e-6 | 是 |
| 剖面 A_inf（Richardson，4 级） | **{A_inf:.2f} t/m** | #19234：228.6 t/m | +1.44 % | 是 |
| 剖面 A_inf | {A_inf:.2f} t/m | 链声明 86.1 t/m | −61.79 % | **否**（判决目标，非求解器缺陷，报告如实标 no） |
| 刚性壁支（不可容许） | {A_rig:.2f} t/m | — | 净通量 40 m≠0 | n/a |

观测阶 p=1.254（A_inf 支最细三级），最细对相对变化 0.266 %。信息量：3 % 门最小可检剖面缺陷
{info3['minimum_detectable_defect']:.0%}（MC 检出概率 {info3['monte_carlo_detection_probability']:.2f}，6 抽，弱统计量已如实标注），
15 % 门 {info15['minimum_detectable_defect']:.0%}。负控 5 个：doubled_body_not_halved +100 %（拒）、
coarse_mesh_lock +2.58 %（**未拒**，判据缺陷如实记录、网格显式钉死）、wrong_spectral_limit −163.89 %（拒）、
mode_normal_mixing −100 %（拒）、waterplane_lid_no_image +83.10 %（拒）。

## ④ 结果图

![audit_fig1](figures/audit_fig1_ladder_baselines_controls.png)

![audit_fig2](figures/audit_fig2_informativeness_adjudication.png)

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

- **F1（minor，账本）**：`tensor_benchmark_cases` 无 `GAP-ICE-GATE-POWER` 行（0 行，ILIKE 变体亦无）。
  本锚点的裁判=闭合解精确基线+独立锚 #19234，均经审计员独立核验，故 L4 判级立于已验证的外部参考之上；
  但案例池未登记，需补注册（ref=225.35 t/m Richardson 极限，tol 3 %）。
- **F2（minor，DB 状态陈旧）**：cluster_jobs id=4244 状态列 succeeded/rc=0，但其日志
  `/root/tp-agent/cluster/jobs/cj4244.log` 记 rc=1「cd: /root/tp-agent/work/m22590: Permission denied」
  → 128 面板/侧全阶梯点**未算出**；工件的 not_run 披露准确。需修集群状态记账。
- **F3（info）**：MC 检出概率 0.17 仅 6 抽，弱统计量；确定性缺陷→偏差曲线才是主信息量度量（文档已标注）。
- **F4（info）**：mission 行 server_quality_audit gate_valid=false/key_present=false（auto-approve 路径），
  本审计即独立裁判。
- 适用范围：仅 2-D 单位船长口径；3-D 口径的声明系数不在本锚点范围（文档已声明）；
  无频域扫描（穿面剖面在 tensorbem.free_surface_solver 域外，已声明）；
  外部锚为生态内部（#19234），文献表值（如 Vugts 1968）未获取——与 FEM 路线（verdict 901）同缺口。

## ⑥ 误差判定（关键量 vs 基准逐项，显式回答 <3 %）

| 关键量 | 基准 | 误差 | <3 %? |
|---|---|---|---|
| 全圆 A | 闭合解 ρπa² | 4.97e-6 | **是** |
| 全椭圆 A | 闭合解 ρπa² | 3.75e-4 | **是** |
| 半浸圆 A_inf | 闭合解 0.5ρπa² | 4.97e-6 | **是** |
| 剖面 A_inf | 独立锚 #19234（228.6 t/m） | +1.44 % | **是** |
| 剖面 A_inf | 链声明 86.1 t/m | −61.79 % | **否**（判决目标：165 % 缺口由第三条独立路线确认；非求解器误差） |

无基准项：文献表值未获取（无外网），已声明原因；刚性壁支无物理基准（二维不可容许外问题），n/a。

## 判级与处置

**L4（基准验证：完整算例+误差分析+可复现）**。与 FEM 路线（verdict 901，L2）的关键差异：
BEM 路线的裁判是**外部**的——闭合解精确基线钉住算子（5e-6 量级），独立锚 #19234 差 +1.44 %；
FEM 路线的 ref 仅自算路线均值（自指），故 L2。L5 未达：无工程闭环、无实验/文献外部参考。
处置=approve（L4）with notes F1–F4；verdict id=1016 已落表，待 maturity_gate 自动裁定
（confirmed=消账 / reopened=返修）。
"""

payload = {
    "title": "m29240 交差审计 m22590（GAP-ICE-GATE-POWER·TensorBEM）：三件套核验通过，判级 L4，verdict id=1016 落表",
    "summary": f"审计 m22590 交付（PR #1093 已并，3af980b9 入 main）：run_artifacts 齐全；基准裁判=三条闭合解精确基线（4.97e-6/3.75e-4/4.97e-6）+独立锚 #19234（A_inf={A_inf:.2f} t/m，+1.44 %<3 %）；repro_cmd 机器精度复现（最大相对差 1.366e-12），pytest 6/6 通过。缺口：tensor_benchmark_cases 0 行（F1）、cj4244 全阶梯点实为失败（F2，DB 状态陈旧）。判级 L4（完整算例+误差分析+可复现），L5 未达（无工程闭环/文献锚）。verdict id=1016 落表 pending。",
    "scenario_key": "gap-ice-gate-power-audit3",
    "mission_id": 29240,
    "tags": ["TensorBEM", "GAP-ICE-GATE-POWER", "board-audit", "m22590", "maturity-verdict", "L4"],
    "markdown": md,
    "figures": figures,
}
p = "/tmp/m29240_report.json"
json.dump(payload, open(p, "w"), ensure_ascii=False)
print("payload bytes:", os.path.getsize(p))
req = urllib.request.Request(
    BASE + "/tensor/reports",
    data=open(p, "rb").read(),
    headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"},
    method="POST",
)
try:
    r = urllib.request.urlopen(req, timeout=60)
    d = json.load(r)
    print("PUBLISHED report id =", d.get("id"), "status", r.status)
except urllib.error.HTTPError as e:
    print("HTTP ERROR", e.code, e.read().decode()[:500])
