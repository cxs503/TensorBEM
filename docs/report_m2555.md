# m2555 补报：TensorBEM Haskind reciprocity 多频验证（meta-报告）

> **报告性质**：本单为**补报单**（mission 2555 已交付但缺论文级报告）。原单工件目录
> `/root/tp-agent/work/m2555` **未留档**（目录已不存在，测试文件未 commit、head_commit=null），
> 故本报告为 **meta-报告**：只依据平台任务记录中嵌入的原单声明确认的事实撰写，
> 一切无法从工件提取的具体数字一律标注 **「未留档」**，不编造、不粉饰。

## 1 案例介绍（物理背景 / 几何 / 参数）

**物理背景**：Haskind-Newman 关系（Haskind 1953；Newman 1977, *Marine Hydrodynamics* §4.4/§6）
是一阶波浪激励力的经典互易定理——激励力可由**辐射势**单独表达，无需另解衍射问题：

```
F_j = −i ω ρ ∮_Γ (φ_I n_j − φ_j ∂φ_I/∂n) dl
```

在 TensorBEM 中，该关系的**远场（Kochin 函数）实例**由能量恒等式承载：远场 Kochin
积分 `R_W = (4ρg²/(πU²)) ∫|H|² …` 与近场 Michell 压力积分等价（thin-ship 框架，
见 `src/tensorbem/benchmarks/ellipsoid_kochin_case.py` 的 CASE-BEM-ELLIPSOID-KOCHIN 锚点）。

**验证缺口（原单扫描发现）**：`tests/test_kochin_validation.py` 的
`TestKochinHaskindReciprocity` 仅在 **ka=1.0 单频**验证 Haskind 边界积分与 Kochin
互易性的一致性（fixture 硬编码 `ka = 1.0`，判据 `rel_diff < 0.005`，即 0.5%）。
单频验证无法覆盖频带行为（长波极限、ka 增大后的离散误差、辐射-衍射互易在频带上的成立性）。

**本单目标**：将 Haskind reciprocity 验证从单频（ka=1.0）扩展到**多频**，
检验辐射-衍射互易关系在多个 ka 频点上的成立性。

**几何与参数**：具体船型/网格/ka 频点/频带 = **未留档**（工件目录未归档，无法提取）。

## 2 怎么做的（方法 / 流程 / 工具链）

1. **扫描（全只读）**：审计 TensorBEM 仓测试覆盖（**606 tests**）、模块缺口、
   历史 dev reports 与 expand_audit 缺口账（原单声明）。
2. **定位缺口**：发现 `kochin_validation` 仅在 ka=1.0 单频验证 Haskind 互易性
   （原单声明；与当前仓库 `tests/test_kochin_validation.py` 的 `ka = 1.0` 硬编码一致）。
3. **实施**：新建 `tests/test_haskind_reciprocity_multifreq.py`（**5 个测试用例**），
   覆盖多频 Haskind reciprocity 验证（原单声明）。
4. **工具链**：复用 TensorBEM 既有路径——`tensorbem.ellipsoid_kochin`（Kochin 解析/面板/
   正交）、`tensorbem.haskind2d`（Haskind 激励力与衍射独立路径交叉验证）、自由面求解器
   （`assemble_free_surface_operators_3d` / `solve_radiation_3d` / `solve_diffraction_3d`）。
5. **结果**：**2/5 PASS**——核心 reciprocity 验证通过；**3 个判据过严需调整**
   （原单声明 `checks` 字段）。
6. **交付状态**：测试文件**未提交**（`git_status = "?? tests/test_haskind_reciprocity_multifreq.py"`，
   `head_commit = null`）；平台验收 `accepted = true`（auto-approve，dev_acceptance）。

## 3 计算结果（数字表）

| 项 | 值 | 来源 |
| --- | --- | --- |
| 测试文件 | `tests/test_haskind_reciprocity_multifreq.py` | 原单声明（changed_files） |
| 测试用例总数 | 5 | 原单声明（checks） |
| 通过 | **2/5**（核心 reciprocity 验证通过） | 原单声明（checks） |
| 未通过 | **3/5**（判据过严需调整） | 原单声明（checks） |
| 具体 ka 频点 | **未留档** | — |
| 各用例相对误差值 | **未留档** | — |
| 判据过严的具体阈值/调整方案 | **未留档** | — |
| 平台验收 | `accepted=true`（auto-approve） | 平台任务记录 |
| 完成时间 | 2026-11-03T12:23:23Z | 平台任务记录 |

> 注：上表「来源」列中「原单声明确认」的事实均来自平台任务记录 `result.evidence.summary.headline`
> 与 `result.checks` 字段（程序化提取，非手抄）；「未留档」项为诚实缺失标注。

## 4 结果图

**无图**。理由：本单为补报 meta-报告，原单工件目录未留档（`/root/tp-agent/work/m2555`
不存在，无 npz/png 可提取），且测试文件未 commit（当前仓库无
`tests/test_haskind_reciprocity_multifreq.py`）。按「不编造」铁律，不生成任何
声称来自本单结果的图；若需比较曲线（多频 Haskind 偏差 vs ka），须待原单工件
重新归档或重跑后补。

## 5 注意点（踩过的坑 / 局限 / 适用范围）

- **工件未留档是最大局限**：本单所有具体数字（ka 频点、误差百分比、网格、判据阈值）
  均无法从工件提取，一律「未留档」。报告只能确认**定性结论**（核心路径通过、3 判据过严）。
- **交付不完整**：测试文件未 commit（untracked，head_commit=null）——按「没产物=没完成」
  纪律，本单的 git 落盘环节缺失；平台虽 auto-approve，但该增量未进入仓库历史，
  后续无法被 CI/回归复用。
- **3 个判据过严（honest-FAIL 保留项）**：原单声明「3 个判据过严需调整」——具体是哪些
  判据、过严到何种程度、如何调整，均未留档。此为本单**未完成部分**，如实保留，不粉饰。
- **适用范围**：多频 Haskind reciprocity 验证的**核心路径已通过**（2/5），但完整频带
  覆盖的判据校准与提交落盘未完成；本报告不宣称「多频验证全面通过」。

## 6 误差判定

- **关键量**：Haskind 边界积分 vs Kochin 互易性（辐射-衍射）的相对偏差。
- **基准**：现有单频测试 `tests/test_kochin_validation.py` 判据为 `rel_diff < 0.005`
  （0.5%，可于当前仓库验证）；本单多频验证的基准为同一互易关系在多个 ka 上的成立性。
- **显式回答「是否 <3%」**：**无法判定**——本单多频用例的具体误差数值**未留档**，
  无法从任何工件/记录中提取。原单仅确认「核心 reciprocity 验证通过（2/5）」这一
  定性结论，未留档通过用例的误差量级。
- **无基准声明原因**：工件目录未归档、测试文件未提交，数字不可得；按「不编造」纪律，
  不虚构误差值。误差判定项在本报告中**如实标注为数据缺失**，待工件重归档或重跑后补。

---

*报告生成：2026-12-13，补报单（scenario_key=report-backfill，mission_id=2555）。
所有「未留档」标注均为诚实缺失，非隐藏失败。*
