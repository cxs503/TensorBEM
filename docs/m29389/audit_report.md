# 交差审计 m18739（CASE-BEM-HULME-HEMISPHERE）：基准裁判核验与 L2 判级

**审计单 m29389 · verdict #1064 · verdict_by=board-audit · 裁定级别 L2（独立功能实现）**

## ① 案例介绍（物理背景/几何/参数）

被审对象 = m18739（TensorBEM，status=succeeded，PR #886 merged）：CASE-BEM-HULME-HEMISPHERE
锚点的第 2 轮「调研结合」单。物理问题：浮半球（平面与平均自由面齐平，半径 a=1.0 m，无限水深，
ρ=1025 kg/m³，g=9.80665 m/s²）的辐射（surge/heave，单位速度幅值）与迎浪绕射，无量纲波数
ka=k·a，时间约定 exp(−iωt)。基准 = Hulme (1982) J. Fluid Mech. 121:443–463 球谐波-free 多极级数
（本仓实现 `tensorbem.analytic.hulme_hemisphere_radiation`）。

| 参数 | 值 |
|---|---|
| 几何 | 浮半球 a=1.0 m，∇=2.094395 m³，A_wp=3.141593 m² |
| 基准算例频带（case-pool id 138） | ka ∈ (0.2, 0.5, 0.8, 1.0, 1.5, 2.0) |
| 主网格 | subdivisions 4 = 1024 常数面元（CHIEF on） |
| 容差（tensor_benchmark_cases） | <5% per item per ka |
| m18739 目标缺口 | 扩展带 ka ∈ (2.2, 2.58, 3.0, 3.5, 4.0)（首个不规则频率 ka≈2.58 在内） |

## ② 怎么做的（方法/流程/工具链）

审计三步（非重做）：
1. **取证**：读 m18739 的 result（tensor_dev_missions.result）、报告 report_id=17440（六段齐全：
   ①问题设定与基准出处 ②方法与实现 ③参数表 ④对照表 ⑤收敛性与参数敏感性 ⑥失败模式/工件/honest 记账）、
   工作树（已回收，改以远端 main 检出 /root/tp-agent/work/m29389 为事实基线，PR #886 已 merged）。
2. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE
   anchor_slug='CASE-BEM-HULME-HEMISPHERE'` → 容差 <5%/item/ka；逐项复算 results.json 中
   1024 面元 case 网格的 ref vs got（程序化注入，零手抄，见 §③）。
3. **判级+落表**：按 L0–L5 判据核 m18739 交付的功能实质 → L2；INSERT tensor_maturity_verdicts
   （verdict #1064，gate_state=pending 待 maturity_gate 机器复核）。

m18739 交付物核验（changed_files 4 件全部在 main 存在且非占位）：
- `benchmarks/verified/casepool_bem_hulme_hemisphere/band_extension.py`（551 行，预注册实验台：
  单元列表/参考截断阶梯 96-144-192 项/判据 E1–E5 先于数字固定）
- `benchmarks/verified/casepool_bem_hulme_hemisphere/make_band_doc.py`（337 行，程序注入渲染器）
- `tests/test_hulme_band_extension.py`（9 项测试，含「判据必须能翻 FAIL」的反向注入 2 项）
- `docs/hulme_band_extension.md`（研究台文档）

## ③ 计算结果（数字表，程序化注入）

**基准裁判复算（case-pool 138，ka≤2 带，1024 面元 case 网格，|rel err| 逐项）：**

| ka | A11_dimless | A33_dimless | B11_dimless | B33_dimless | Fx_dimless | Fz_dimless |
|---|---|---|---|---|---|---|
| 0.2 | 0.3944% | 0.1556% | 0.9611% | 0.2040% | 0.5164% | 0.0993% |
| 0.5 | 0.4637% | 0.1094% | 0.9877% | 0.0293% | 0.5355% | 0.0080% |
| 0.8 | 0.4239% | 0.1348% | 0.9588% | 0.1609% | 0.5294% | 0.0806% |
| 1.0 | 0.3287% | 0.1827% | 0.9023% | 0.3006% | 0.5076% | 0.1335% |
| 1.5 | 0.0077% | 0.3450% | 0.7291% | 0.6947% | 0.4383% | 0.2466% |
| 2.0 | 0.2284% | 0.5281% | 0.5779% | 1.1301% | 0.3951% | 0.4844% |

**四项门（results.json verdict，复算一致）：**
- G1 带内最大 |rel err| = 1.1480%（B33_dimless @ ka=2.0）< 5% → **PASS**
- G2 几何前置：体积 0.587%、水线 0.161%（门 2%）→ **PASS**
- G3 加密不变差：256 面元 4.755% → 1024 面元 1.148% → **PASS**
- G4 参考自收敛：96→144 项最大漂移 6.464e-05（×155 余量）→ **PASS**
- 总判定 **PASS**（与 tensor_benchmark_cases 行内 signed 记录「measured max 1.148%」一致）

**m18739 本轮实跑部分**：参考级数阶梯 ka=2/2.58/3/4 × 96/144/192 项（漂移 ~1e-5 量级，
ka=4 处 144→192 漂移 7.42e-05）；测试 `PYTHONPATH=src python -m pytest
tests/test_hulme_band_extension.py -q` → **9 passed**（m18739 当时 8 passed/1 skipped，
skip 项 test_committed_extension_artifact_recomputes 因后续 m20034 提交工件后转 pass，本审计复跑确认）。

**m18739 未跑出（honest 记账，不冒充达标）**：扩展带 ka∈(2.2,4.0) 的 BEM 单元与 E1–E5 裁定
（fail_stage=study_run_incomplete：fork 池死锁 + 本地 120 s 命令上限 + 集群排队 139 位未派发）。
该缺口后由 m20034 补跑：E1 在 ka=4 翻 FAIL（8.94% > 5%，A11_dimless）——即本路线带内上限
ka≈3.5，与 m18739 预注册判据「不许事后放宽」一致。

## ④ 结果图

图 1：ka≤2 带 6 个无量纲量 ref（Hulme 1982，144 项）vs got（TensorBEM 1024 面元）比较曲线
（matplotlib 生成，数据程序化取自 results.json，零手抄）。

## ⑤ 注意点（坑/局限/适用范围）

1. **归属切分**：ka≤2 基准算例（case-pool 138）由 m17292（origin m17181）交付、m17319 签署；
   m18739 的实质交付是扩展带研究台（代码+测试+参考阶梯），扩展带 BEM 数值非 m18739 产出
   （m20034 补跑）。verdict 按 m18739 自身交付判级，不借后续单的数字抬级。
2. **工件归属**：`band_extension/results.json` 由 m20034 提交（git_head 92f4014d，dirty=True）；
   其中 reference_ladders 为确定性参考值（与 m18739 实跑阶梯同值），cells 为 m20034 的 BEM 解。
   本 verdict 的 run_artifacts 指针指向该文件，特此写明差异，不虚标。
3. **figure.png 缺失**：case 目录 report.md 声称的 figure.png 不在 main（仅 results.json/report.md/
   reference.json/evidence.json 在）；不影响基准裁判（数字以 results.json 为准），但工件清单与
   报告声称存在 1 处不一致，已如实记录。
4. **适用边界**：本路线（Kelvin Green 函数常数面元 BIE + CHIEF）在 ka>3.5 的带内上限已由
   m20034 补跑钉住（ka=4 处 8.94%）；ka>2 段的第三方独立轴（capytaine lid 路线）仍缺。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

- 基准容差（tensor_benchmark_cases，唯一裁判）：**<5% per item per ka**。
- 复算最大误差 **1.148%**（B33_dimless @ ka=2.0，1024 面元）：**<5% → 达标**；
  同时 **<3% → 是**（1.148% < 3%）。
- 几何前置（体积 0.587%、水线 0.161%）< 2% → 达标。
- 参考自收敛（漂移 6.46e-05，×155 余量）→ 达标。
- 扩展带（ka 2.2–4.0）：m18739 未跑出，**无 got 数值，不判达标**（honest）；后续 m20034 补跑
  ka=4 处 8.94% > 5% → 该段 FAIL（非 m18739 责任，如实记录）。
- **结论：m18739 交差核验通过（honest 部分分成立）；判级 L2（独立功能实现：真代码
  输入→计算→输出 + 9 项测试 + 参考阶梯实跑），未达 L3（无主求解器/平台侧集成调用）、
  未达 L4（扩展带 ref vs got 非 m18739 产出）。verdict #1064 已落表，待 maturity_gate 复核。**
