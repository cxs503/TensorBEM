# m30737 — TensorBEM Helmholtz 球 Mie 级数验证（总散射截面 + 后向散射强度）

**Mission**: m30737 · **Scenario**: `tensorbem-helmholtz-sphere-mie` · **Verdict**: **PASS**

## 交付物

| 路径 | 内容 |
|---|---|
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/results.json` | 逐档 ka 的散射截面/后向强度/Mie 解析值/相对误差 + sha256（零手抄源） |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/verdict.json` | PASS/FAIL 判据 |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/case.json` | 案例规格 + 参考值溯源 |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/run.py` | 一键复现（全量） |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/run_case.py` | 分片运行器（集群并行） |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/merge.py` | 分片结果零手抄组装 |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/directivity.py` | 远场方向性（BEM vs Mie） |
| `papers/artifacts/tensorbem-helmholtz-sphere-mie/fig_*.png` | 4 张结果图 |
| `build_m30737_report.py` | 论文级报告构建 + 发布 |

## 结果摘要（全部数字来自 results.json，零手抄）

| ka | 网格 | 面板 | sigma/πa² 相对误差 | 后向 \|f(π)\|² 相对误差 | 判定 |
|---|---|---|---|---|---|
| 0.5 | sub=3 | 1280 | 1.448% | 1.378% | PASS |
| 1.0 | sub=3 | 1280 | 0.989% | 0.637% | PASS |
| 2.0 | sub=4 | 5120 | 0.128% | 0.451% | PASS |
| 4.0 | sub=4 | 5120 | 0.158% | 0.114% | PASS |
| 8.0 | sub=4 | 5120 | 0.372% | 2.271% | PASS |

**最差**：sigma 1.448%（<5% 容差）；后向 2.271%（<10% 容差）。

## 验证

1. **Mie 参考独立复算**：自写部分波求和（N=50..120 收敛到 10 位），双路交叉——
   (a) 与仓库 `rigid_sphere_scattering_cross_section` 一致到 1e-5；
   (b) 部分波求和 vs 直接远场积分（400 点梯形）一致到 <1e-4。
2. **BEM 求解**：`tensorbem.acoustic3d.solve_rigid_scattering`（CHIEF n=5），
   ka≤1 本地（~20 s/档），ka≥2 集群（32 核，~7 min/档）。
3. **报告**：已发布（id 29177），含 4 图（sigma/后向/收敛/方向性）。

## 注意点

- 既有 BEM-HELMHOLTZ-SPHERE-SCATTERING 的 `results.json` 中 `ff_mie` 在 θ=180°
  携带 m30680 修复前的 `i^n` 因子（陈旧数据），本单不引用，后向强度全部独立复算。
- ka=8 用 sub=4（5120 面板，~16 面板/波长）已足够（sigma 0.37%、后向 2.27%）；
  sub=5（20480 面板）细网格收敛分片在飞行中（cj8752/cj8753），若完成将并入。
- ka=8 接近球内 Dirichlet 特征值 `j_4` 零点（ka≈8.18），CHIEF n=5 有效压制。
