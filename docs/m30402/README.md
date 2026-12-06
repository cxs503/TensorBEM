# m30402 — BEM-SPHERE-SHELL-ELEC 求解器修正 R2（PASS）

**锚点:** BENCH-BEM-SPHERE-SHELL-ELEC · **上轮:** m30338 FAIL（V_mid 1.348% > 1%）· **本轮:** PASS（V_mid 3.5e-9 相对）

## 根因

icosphere 面片是**扁平三角形**（顶点在球面、面片内凹，位移=矢高 O(h^2)）。本案例精确单层密度在每球面为常数（sigma_in=2, sigma_out=-0.5），BEM 误差纯几何；中点电势 V(1.5)=+1.333−1.0 是两个 O(1) 项之差，把每面 ~0.3% 矢高误差放大到 1.348%。flat 路径收敛阶 1.95/1.99（O(h^2)），2048-tri 预算内压不进 1%。

## 修正

- 新库模块 `src/tensorbem/spherical_panels3d.py`：扁平面板求积**径向投影**到球面，精确面积 Jacobian `R^2 d/|q|^3`（d=面板平面到球心距离）；配点=质心径向投影；自项=切平面极坐标扇区求积（1/r 奇点投影后可去，被积函数光滑，极限 R/d）。
- `benchmarks/BEM-SPHERE-SHELL-ELEC/run.py`：默认 `--panel-geometry spherical`；`flat` 保留（`--panel-geometry flat` 复现 m30338 行为）。电容改用球面面积（投影权之和，常数精确）。
- 参考值/容差/判级未动。

## 结果（目标网格 sub=3，1280 面片/表面）

| 量 | 相对误差 |
|---|---|
| V(1.5 m) | 3.5e-9 |
| C | 5.5e-7 |
| E_r(a) | 5.9e-7 |

收敛：flat 20.63%→5.35%→1.35%→0.34%（O(h^2)）；spherical 80 面片即达求积底噪（~1e-8 相对，sub=1..4 全部）。

## 验证

- `tests/test_bem_sphere_shell_elec_regression.py`（5 项全过）：投影点在球面+逐面板球面面积精确（球面过剩公式独立值）；闭曲面行和不变量（单位密度行和=R）；自项双向收敛；端到端 320 面片/表面 <1%（flat 负对照 5.35% 钉住缺陷）。
- 自项与"高阶离对角 + R−行和"分解互证 2.5e-16。
- sub=4 重计算经 cluster_queue（cj8014，8 核，n315）。

## 工件

- `benchmarks/BEM-SPHERE-SHELL-ELEC/`：case.json、run.py、make_figures.py、results.json、verdict.json、fig_potential_profile.png、fig_convergence.png
- `src/tensorbem/spherical_panels3d.py`
- `tests/test_bem_sphere_shell_elec_regression.py`
- 本报告目录：build_report.py（报告数字全部从 JSON 工件注入）、post_report.py（凭据走环境变量）

## 复现

```
python3 benchmarks/BEM-SPHERE-SHELL-ELEC/run.py --a 1.0 --b 2.0 --V0 1.0 --panels 2048 --json results.json
python3 -m pytest tests/test_bem_sphere_shell_elec_regression.py -q
```
