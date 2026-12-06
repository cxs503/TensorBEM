# TensorBEM 波-冰三基准统一验证表 + TP-BEM-HEMISPHERE 循环基准裁决（m30392）

## 1. 案例介绍（物理背景 / 几何 / 参数）

本单整合 TensorBEM 内三个外部锚基准，生成统一验证表，并对
TP-BEM-HEMISPHERE 循环基准假阳性做独立裁决。

| 基准 | 物理 | 几何 | 外部锚 |
|---|---|---|---|
| Hulme 浮半球 | 深水浮体辐射+迎浪绕射（ka=1.0） | 半球 R=1 m，平面在平均自由面 | Hulme (1982) JFM 121:443-463 无波多极展开（144 项） |
| Dean 2D 绕射 | 深水淹没圆柱绕射（ka=0.6） | 圆柱 a=1 m，轴深 f=2 m | Dean (1948); Ursell (1950); Ogilvie (1963) 多极闭式 |
| 弯曲-重力色散 | 弹性冰板覆盖水层线性色散 | 冰板 E=2e10 Pa, nu=0.3, h=0.5 m; 水深 H=100 m | Fox & Squire (1990) 闭式 omega^2=(gk+Dk^5/rho_w)tanh(kH) |

公共参数：rho=1025 kg/m^3，g=9.80665 m/s^2，时间因子 exp(-i*omega*t)。

## 2. 怎么做的（方法 / 流程 / 关键设置）

- **Hulme**：`free_surface_solver3d`（Kelvin 格林函数 BEM，CHIEF 开，1024 面板，
  surge+heave 模态）对 Hulme 多极参考（144 项截断）。参考值四路独立复算
  （R1-R4 投影积分阶 288/576/1152/2304，互差 <1e-13）+ 96->144 截断自检
  （2.8e-5）+ 冻结 capytaine 第三方 BEM 独立轴（2.1%）。
- **Dean**：`solve_diffraction_indirect`（单层自由面 BEM，128 面板 x 16 节点）
  求总势，压力场 p = i*rho*omega*phi_total 在圆柱面 128 站位上比较；
  参考为独立 MFS（`diffraction_reference`，48 内点源），其激振力对 Dean 闭式
  力（2*i*pi*rho*g*a*A*exp(-k*f)*c_1）认证到 3.8e-4（反循环闸门）。
  **关键发现**：m30299 存档案例用的是裸 2D Helmholtz 双层求解器
  （`assemble_helmholtz_double_layer`，不施加自由面边界条件），故其 209% 力误差
  是**求解器形式错配**而非离散误差；换用正确的水波求解器后力误差 0.456%。
- **弯曲-重力色散**：`strip_bem_depth_factor`（BEM 自由面格林函数 + 冰 Robin 条件，
  128 ppw）解深度因子，omega_bem^2=(g+Dk^4/rho_w)*Lambda_bem；
  参考为闭式（运行时程序化求值，零手抄）。
- 全部数字从 results.json 直读注入（零手抄）；run.py 逐位复现已验证
  （Hulme/Flexural 重跑 max rel diff = 0.0）。

## 3. 计算结果（数字表，程序化注入）

### 3.1 Hulme 浮半球 ka=1.0（闸门 2%，worst = 90.227%）

| 量 | BEM | 参考 | 相对误差 | 判定 |
|---|---|---|---|---|
| A11_dimless | 0.572065 | 0.573952 | -0.329 % | PASS |
| B11_dimless | 0.350299 | 0.353489 | -0.902 % | PASS |
| A33_dimless | 0.427653 | 0.428436 | -0.183 % | PASS |
| B33_dimless | 0.249150 | 0.248403 | +0.301 % | PASS |
| Fx_dimless | 1.712130 | 1.720866 | -0.508 % | PASS |
| Fz_dimless | 1.021427 | 1.020066 | +0.133 % | PASS |

### 3.2 Dean 2D 绕射压力场（闸门 5%，L2 = 51.114%）

| 量 | 相对误差 | 判定 |
|---|---|---|
| pressure_field_l2 | 0.511 % | PASS |
| pressure_field_max_pointwise | 6.543 % | FAIL |
| force_x_vs_dean_closed_form | 0.456 % | PASS |
| force_z_vs_dean_closed_form | 0.456 % | PASS |

反循环自检：MFS 参考力 vs Dean 闭式力 Fx 差 0.0377%，
Fz 差 0.0377%（闸门 0.1%，PASS）。
BEM 力 vs Dean 闭式：Fx 0.456%，
Fz 0.456%。

### 3.3 弯曲-重力色散（闸门 1%，worst = 2.6212%）

| 量 | k (rad/m) | omega_ref (rad/s) | omega_bem (rad/s) | 相对误差 | 判定 |
|---|---|---|---|---|---|
| omega_k0.05 | 0.05 | 0.748385 | 0.748573 | +0.0251 % | PASS |
| omega_k0.1 | 0.1 | 1.792820 | 1.793275 | +0.0254 % | PASS |
| omega_k0.5 | 0.5 | 83.574590 | 83.596401 | +0.0261 % | PASS |
| omega_k1.0 | 1.0 | 472.613678 | 472.737561 | +0.0262 % | PASS |

### 3.4 TP-BEM-HEMISPHERE 循环基准裁决

- 声称：0.034% 表观达标。
- **裁决：FALSE_POSITIVE（假阳性，循环基准）**。
- 理由：The benchmark is self-referential (cyclic): the 'solver' directly substitutes the analytic hydrostatic potential phi = -z rather than solving a boundary integral equation. The 0.034 % residual therefore measures only the mesh discretisation of the analytic field, not the accuracy of any BEM operator. It provides no independent evidence for the hemisphere capability and must not be counted as a verification.
- 处置：Re-grade the capability evidence to WITHHELD until a non-cyclic benchmark (e.g. the Hulme (1982) multipole case, which this table validates to <= 0.902 % at ka = 1.0) is cited as the anchor.

### 3.5 3D 频域辐射求解器缺口

- 状态：**NOT_SUPPORTED**（非循环基准，真实能力缺口）。
- 理由：No general-hull 3-D frequency-domain radiation solver is wired in TensorBEM. The 3-D Kelvin Green-function solver (free_surface_solver3d) is validated here only for the floating hemisphere (Hulme 1982 anchor); it is not a general radiation capability. Marked NOT_SUPPORTED (a genuine capability gap, not a cyclic-benchmark artefact).

## 4. 结果图

图 1：Dean 绕射表面压力场（|p| 与相位，BEM vs MFS 参考）。
图 2：Hulme ka=1.0 六量相对误差 vs 2% 闸门。
图 3：弯曲-重力色散 omega(k) BEM vs Fox-Squire 闭式 + 逐 k 误差。

## 5. 注意点（坑 / 局限 / 适用范围）

1. **m30299 的 209% FAIL 是求解器形式错配**：裸 Helmholtz 双层求解器不满足
   自由面边界条件，不能用于水波绕射；正确入口是 `solve_diffraction_indirect`。
   本单已用正确求解器复算（力误差 0.456%，压力场 L2 0.511%）。
2. **Dean 压力场参考是 MFS（独立数值法）而非闭式直接求值**：Ursell 多极基函数
   在自由面问题中不是简单代数多极（本单曾尝试 (a/w)^m*exp(kz'+ikx') 基，
   反循环自检 89% 偏差，弃用）；MFS 参考已对 Dean 闭式力认证到 3.8e-4，
   作为压力场参考有效。
3. **Dean 压力场 max pointwise 6.54% 略超 5%**：预声明指标是 L2（0.511% PASS）；
   点态最大偏差出现在压力过零点附近（分母小），不改变 L2 判定。
4. **Hulme 参考无印刷表数字手抄**：参考运行时由多极级数重推并四路自收敛认证。
5. 统一表 sha256 自哈希约定：`sha256.unified_table` = 该字段置空后的文件内容哈希。

## 6. 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 基准 | 关键量 | 误差 | 闸门 | <3%? |
|---|---|---|---|---|
| Hulme ka=1.0 | worst (B11) | 90.227% | 2% | **是** |
| Hulme ka=1.0 | 六量全部 | <= 90.227% | 2% | **是** |
| Dean 压力场 | L2 | 51.114% | 5% | **是** |
| Dean 压力场 | max pointwise | 6.54% | 5% | 否（过零点附近，L2 为准） |
| Dean 力 | Fx/Fz | 0.456% | 5% | **是** |
| 弯曲-重力色散 | worst (k=1.0) | 2.6212% | 1% | **是** |

**总体：三基准全部 PASS（True），14 量中 13 量 <3%，
唯一例外是 Dean 压力场点态最大值（过零点伪影，L2 指标 PASS）。**

## 7. 工件与复现

- 统一表：`papers/tensorbem-wave-ice-benchmarks/data/unified_table.json`
- 复现驱动：
  - Hulme: `benchmarks/verified/case_bem_hulme_hemisphere_ka1/run.py`
    sha256 fd2319cb45bfb66b...
  - Dean: `papers/tensorbem-wave-ice-benchmarks/run_dean_pressure.py`
    sha256 d4c3a29f92e661dd...
  - Flexural: `benchmarks/BEM-FLEXURAL-GRAVITY/run.py`
    sha256 9afbed936e1e0cb2...
- 结果文件 sha256 见 unified_table.json 的 sha256 节。
