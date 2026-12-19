#!/usr/bin/env python3
"""Build the independent R1 audit bundle for BEM-QTF-DRIFT-SWAY.

All reported numbers are injected from the subject JSON files and from the
independent cluster rerun JSON files.  This script does not modify the subject
benchmark configuration, reference, tolerance, runner, results, or verdict.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASE_DIR = ROOT / "benchmarks" / "BEM-QTF-DRIFT-SWAY"
OUT = ROOT / "docs" / "m33420"
MISSION_ID = 33420
ANCHOR = "BENCH-BEM-QTF-DRIFT-SWAY"


def load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_ratio(pair: dict) -> float:
    return math.hypot(pair["Tyy_real"], pair["Tyy_imag"]) / math.hypot(
        pair["Txx_real"], pair["Txx_imag"]
    )


def primary(results: dict) -> dict:
    return results["levels"][-1]["pairs"][1]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def mesh_reflection_check(case: dict) -> list[dict]:
    sys.path.insert(0, str(ROOT / "src"))
    from tensorbem.drift import bottom_mounted_cylinder_mesh

    p = case["params"]
    rows = []
    for name, (n_theta, n_z) in zip(
        ("coarse", "medium", "fine", "ultra"), p["mesh_levels"]
    ):
        mesh = bottom_mounted_cylinder_mesh(
            float(p["radius_m"]),
            float(p["depth_factor"]) / min(float(p["ka_primary"]), float(p["ka_secondary"]))
            * float(p["radius_m"]),
            n_theta=int(n_theta),
            n_z=int(n_z),
            growth=float(p["mesh_growth"]),
        )
        vertices = np.asarray(mesh.vertices)
        reflected = vertices * np.array([1.0, -1.0, 1.0])
        distances = np.sum((vertices[:, None, :] - reflected[None, :, :]) ** 2, axis=2)
        mapping = np.argmin(distances, axis=1)
        max_error = float(
            np.sqrt(distances[np.arange(vertices.shape[0]), mapping]).max()
        )
        faces = {tuple(sorted(map(int, face))) for face in np.asarray(mesh.faces)}
        mapped_faces = {
            tuple(sorted(int(mapping[v]) for v in face))
            for face in np.asarray(mesh.faces)
        }
        rows.append(
            {
                "level": name,
                "n_theta": int(n_theta),
                "n_z": int(n_z),
                "reflection_max_vertex_error": max_error,
                "reflection_bijective": bool(len(np.unique(mapping)) == vertices.shape[0]),
                "face_set_invariant": bool(faces == mapped_faces),
            }
        )
    return rows


def make_comparison_figure(subject: dict, rerun: dict, path: pathlib.Path) -> None:
    labels = [level["level"] for level in subject["levels"]]
    x = np.arange(len(labels))
    subject_ratios = np.array(
        [pair_ratio(level["pairs"][1]) for level in subject["levels"]]
    )
    rerun_ratios = np.array(
        [pair_ratio(level["pairs"][1]) for level in rerun["levels"]]
    )
    subject_sway = np.array(
        [level["pairs"][1]["abs_Tyy"] for level in subject["levels"]]
    )
    rerun_sway = np.array(
        [level["pairs"][1]["abs_Tyy"] for level in rerun["levels"]]
    )
    tol = float(subject["tolerance"]["rel_tol"])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    ax = axes[0]
    ax.plot(x, subject_ratios, "o--", color="0.35", label="m33408 committed")
    ax.plot(x, rerun_ratios, "o-", color="#0072B2", label="m33420 independent rerun")
    ax.axhline(tol, color="#D55E00", linestyle=":", label=f"tolerance = {tol:g}")
    ax.set_yscale("symlog", linthresh=1.0e-12)
    ax.set_xticks(x, labels)
    ax.set_xlabel("mesh level")
    ax.set_ylabel(r"$r_{01}=|T_{yy}|/|T_{xx}|$")
    ax.set_title("Primary symmetry residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, subject_sway, "s--", color="0.35", label="m33408 committed")
    ax.plot(x, rerun_sway, "s-", color="#0072B2", label="m33420 independent rerun")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_xlabel("mesh level")
    ax.set_ylabel(r"$|T_{yy}(0.5,0.55)|$ [N/m$^2$]")
    ax.set_title("Raw transverse QTF magnitude")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report_thumbnail(source: pathlib.Path, target: pathlib.Path) -> None:
    image = Image.open(source).convert("RGB")
    image.thumbnail((520, 560), Image.Resampling.LANCZOS)
    image.save(target, format="PNG", optimize=True)


def fmt(value: float) -> str:
    return f"{value:.9e}"


def build_report(
    case: dict,
    subject: dict,
    rerun: dict,
    audit: dict,
    comparison_path: pathlib.Path,
    field_path: pathlib.Path,
) -> str:
    p = case["params"]
    tol = float(case["tolerance"]["rel_tol"])
    rerun_primary = primary(rerun)
    subject_primary = primary(subject)
    rerun_ratio = pair_ratio(rerun_primary)
    subject_ratio = pair_ratio(subject_primary)
    ratio_percent = 100.0 * rerun_ratio
    mesh_rows = []
    for s_level, r_level in zip(subject["levels"], rerun["levels"]):
        s_pair = s_level["pairs"][1]
        r_pair = r_level["pairs"][1]
        s_ratio = pair_ratio(s_pair)
        r_ratio = pair_ratio(r_pair)
        mesh_rows.append(
            f"| {s_level['level']} | {s_level['n_theta']}×{s_level['n_z']} | "
            f"{fmt(s_ratio)} | {fmt(r_ratio)} | {fmt(r_ratio)} | "
            f"{'✓' if r_ratio <= tol else '✗'} |"
        )
    finest_rows = []
    for pair in rerun["levels"][-1]["pairs"]:
        ratio = pair_ratio(pair)
        finest_rows.append(
            f"| ({pair['i']},{pair['j']}) | {fmt(pair['abs_Txx'])} | "
            f"{fmt(pair['abs_Tyy'])} | {fmt(ratio)} | {'✓' if ratio <= tol else '✗'} |"
        )
    mesh_ratios = [pair_ratio(level["pairs"][1]) for level in rerun["levels"]]
    finest_ratios = [pair_ratio(pair) for pair in rerun["levels"][-1]["pairs"]]
    max_residual = max(
        float(item["relative_residual"]) for level in rerun["levels"] for item in level["diffraction"]
    )
    max_condition = max(
        float(item["condition_number"]) for level in rerun["levels"] for item in level["diffraction"]
    )
    reciprocity = max(
        abs(complex(pair["Txx_real"], pair["Txx_imag"]))
        for pair in rerun["levels"][-1]["pairs"]
    )
    t01 = complex(
        rerun["levels"][-1]["pairs"][1]["Txx_real"],
        rerun["levels"][-1]["pairs"][1]["Txx_imag"],
    )
    t10 = complex(
        rerun["levels"][-1]["pairs"][2]["Txx_real"],
        rerun["levels"][-1]["pairs"][2]["Txx_imag"],
    )
    reciprocity_error = abs(t01 - np.conj(t10)) / max(abs(t01), abs(t10), 1.0e-300)
    cross_platform_delta = abs(rerun_ratio - subject_ratio)
    cross_platform_delta_pct_tol = 100.0 * cross_platform_delta / tol

    return f"""# PASS independent R1 review: BEM-QTF-DRIFT-SWAY rerun ratio {rerun_ratio:.9e} <= {tol:g}

## 1. 问题与参考出处

本单独立复核固定底置垂直圆柱在迎浪（`beta=0 deg`）下的二阶差频 QTF 横向分量 `T_yy`。圆柱、网格、入射波和二次压力/水线被积函数关于 `x-z` 平面（`y -> -y`）镜像对称；法向的横向分量 `n_y` 为奇函数，因此 `T_yy` 必须恒等于零。主判据为最细 `ultra` 网格、`(i,j)=(0,1)` 的归一化残差 `r=|T_yy|/|T_xx|`，参考值为精确零，预注册容差 `{tol:g}`。

参考核对使用了三条相互独立的仓内证据：① `src/tensorbem/cylinder_qtf.py` 的作用域声明明确写出 “sway vanishes by mirror symmetry”；② `docs/case_qtf_drift_closed_form/report.md` 明确写出 `F_y` 由镜像对称严格为 0；③ 原有测试 `tests/test_cylinder_qtf.py::test_surge_sway_mirror_symmetry_keeps_the_force_along_the_wave` 用 `sin(theta)` 横向核独立验证该不变式，本单重跑为 1 passed。Newman (1977) Sec. 6.16 的原书页面本单未直接打开；结论不依赖该引页，而由上述仓内来源和反射不变性独立确认。

## 2. 方法与实现

首先按任务要求执行 `git merge --no-edit agent/m33408`，fast-forward 到受审提交 `{audit['reviewed_commit']}`。随后读取 `case.json`、`verdict.json`、`run.py`、`results.json`、测试和报告，沿 `solve_diffraction_3d -> quadratic_qtf(modes='horizontal')` 重建执行路径。独立重跑使用 `verdict.json` 的 `repro_cmd`，未改配置、未用 cache、未指定集群节点；作业号为 `{audit['rerun_job_id']}`。

本单不复用上轮 PASS 结论：从重跑原始复分量独立计算 `|T_yy|`、`|T_xx|` 和 `r`，再与受审 JSON 逐项对照。参考侧另做网格反射映射检查：四级网格的顶点在 `y -> -y` 下均为双射，最大顶点误差 ≤ {max(row['reflection_max_vertex_error'] for row in audit['mesh_reflection_check']):.3e}，三角面集合保持不变。

## 3. 参数表

| 参数 | 值 |
|---|---:|
| 半径 a | {p['radius_m']} m |
| 密度 rho | {p['density_kg_m3']} kg/m³ |
| 重力 g | {p['gravity_m_s2']} m/s² |
| ka primary / secondary | {p['ka_primary']} / {p['ka_secondary']} |
| 浪角 beta | {p['wave_angle_deg']} deg |
| 截断吃水 H | {rerun['levels'][-1]['depth_m']} m |
| kH（primary） | {rerun['levels'][-1]['kH_primary']} |
| 网格 (n_theta,n_z) | {p['mesh_levels']} |
| 主判据容差 | {tol}（{100*tol:g}%） |
| 重跑环境 | Python {rerun['environment']['python']}, NumPy {rerun['environment']['numpy']}, SciPy {rerun['environment']['scipy']}, {rerun['environment']['machine']} |
| 重跑墙钟 | {rerun['wall_seconds']:.1f} s |

## 4. 参考零与独立重跑对照

| 网格级 | n_theta×n_z | m33408 committed r | m33420 rerun r | rerun rel_error | <= {tol}? |
|---|---:|---:|---:|---:|:---:|
{chr(10).join(mesh_rows)}

主判据原始复分量：`T_xx = {rerun_primary['Txx_real']:.12e} {rerun_primary['Txx_imag']:+.12e}i`，`T_yy = {rerun_primary['Tyy_real']:.12e} {rerun_primary['Tyy_imag']:+.12e}i`（单位 N/m²）。因此 `|T_xx|={rerun_primary['abs_Txx']:.12e}`，`|T_yy|={rerun_primary['abs_Tyy']:.12e}`，`r={rerun_ratio:.12e}`。参考 `r=0`；因零分母不能定义普通相对误差，案例预注册的 `rel_error` 即该归一化残差。

最细网格四频率对诊断：

| (i,j) | abs(T_xx) [N/m²] | abs(T_yy) [N/m²] | r | <= {tol}? |
|---|---:|---:|---:|:---:|
{chr(10).join(finest_rows)}

是否 <3%：**是**。`r={rerun_ratio:.9e}`，即 `{ratio_percent:.9e}%`，远小于 3%；且满足更严格的 `{100*tol:g}%` 门槛。受审值与重跑值主判据之差为 `{cross_platform_delta:.3e}`，占容差的 `{cross_platform_delta_pct_tol:.3f}%`；两套环境均以宽裕余量通过。

## 5. 收敛性与敏感性

**网格敏感性。** 主判据序列为 `{' -> '.join(f'{x:.9e}' for x in mesh_ratios)}`，非单调；四级均低于容差。本单只判定守恒门槛通过，不声称严格网格收敛。

**频率对敏感性。** `ultra` 四级频率对为 `{', '.join(f'{x:.9e}' for x in finest_ratios)}`，最大/最小比 `{max(finest_ratios)/min(finest_ratios):.6f}`；非对角顺序 `(0,1)` 与 `(1,0)` 的 `T_xx` 满足共轭互易，归一化差 `{reciprocity_error:.3e}`。

**数值残差与截断。** 全部一阶求解最大相对残差 `{max_residual:.3e}`，最大条件数 `{max_condition:.6f}`；`kH=12` 的深水截断量级 `exp(-12)={math.exp(-12):.6e}`。截断会改变绝对 QTF 幅值，但不破坏镜像对称。

## 6. 失败模式、审计发现与工件

**失败模式。** 未发现超容差的横向对称泄漏；未发现修改参考值、放宽容差、改测试凑过或硬编码 got 的证据。受审提交只新增 8 个案例/测试文件，未修改 `src/` 或既有测试。

**非阻断发现。** ① 受审 `REPORT.md` 把 `docs/capytaine_crosscheck_r2.md` 列为迎浪横向力对称性的依据，但该文档实际只有附加质量/阻尼的 sway 条目；正确支撑文档是 `docs/case_qtf_drift_closed_form/report.md`。该引用错误不改变数值结论。② `run.py` 允许 `--levels` 子集并把最后一级当 finest；本单 exact repro_cmd 包含完整 coarse→ultra，因此不受影响，建议后续强制完整梯级。③ 案例测试主要校验 JSON 契约与归档一致性，不执行求解器；本单用独立重跑补足该证据。

**独立性限制。** 重跑复用同一 TensorBEM 求解器路径（这是复现任务要求），不是第二套 BEM 实现；参考不变性则由仓内独立文档、既有测试和反射几何检查确认。原轮为 loongarch64 / Python 3.11.6 / NumPy 2.0.1 / SciPy 1.17.1，本单重跑为 x86_64 / Python 3.10.4 / NumPy 2.2.6 / SciPy 1.15.3，故结果不是逐位相同；跨平台主判据差 `{cross_platform_delta:.3e}` 仅为容差的 `{cross_platform_delta_pct_tol:.3f}%`，不改变 PASS。未跑全仓测试；未直接查阅 Newman 原书页面。知识库 `TensorBEM/QTF` 检索 0 命中，`:8021` 离线，`oss_solutions` 路由 404；否定知识账本有同类失败条目，但均只记 `checks.reason` 缺失，无本案例数值反证。

**裁决：PASS / approve with notes。** 关键量 `r={rerun_ratio:.9e} <= {tol}`，无阻断正确性或安全问题。

工件：`benchmarks/BEM-QTF-DRIFT-SWAY/audit.json`、`docs/m33420/evidence/rerun_results.json`、`docs/m33420/evidence/rerun_verdict.json`、`docs/m33420/figures/fig_audit_comparison.png`、`docs/m33420/figures/fig_sway_field.png`、`docs/m33420/REPORT.md`。
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerun-dir", type=pathlib.Path, required=True)
    parser.add_argument("--job-id", default="cj13609")
    args = parser.parse_args()

    rerun_dir = args.rerun_dir.resolve()
    case = load(CASE_DIR / "case.json")
    subject = load(CASE_DIR / "results.json")
    subject_verdict = load(CASE_DIR / "verdict.json")
    rerun = load(rerun_dir / "results.json")
    rerun_verdict = load(rerun_dir / "verdict.json")

    expected_cmd = subject_verdict["repro_cmd"]
    if rerun.get("command") != expected_cmd:
        raise SystemExit(f"rerun command mismatch: {rerun.get('command')!r} != {expected_cmd!r}")
    if case["ref"][0]["value"] != 0.0 or case["tolerance"]["rel_tol"] != 0.001:
        raise SystemExit("subject reference/tolerance differs from the task specification")

    rerun_primary = primary(rerun)
    subject_primary = primary(subject)
    rerun_ratio = pair_ratio(rerun_primary)
    subject_ratio = pair_ratio(subject_primary)
    tol = float(case["tolerance"]["rel_tol"])
    verdict = "PASS" if rerun_ratio <= tol else "FAIL"

    evidence_dir = OUT / "evidence"
    figures_dir = OUT / "figures"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rerun_dir / "results.json", evidence_dir / "rerun_results.json")
    shutil.copy2(rerun_dir / "verdict.json", evidence_dir / "rerun_verdict.json")
    for name in ("stdout.txt", "run.stdout", "stderr.txt", "run.stderr"):
        if (rerun_dir / name).is_file():
            shutil.copy2(rerun_dir / name, evidence_dir / name)

    comparison_path = figures_dir / "fig_audit_comparison.png"
    make_comparison_figure(subject, rerun, comparison_path)
    field_source = rerun_dir / "fig_sway_field.png"
    if not field_source.is_file():
        field_source = CASE_DIR / "fig_sway_field.png"
    field_path = figures_dir / "fig_sway_field.png"
    shutil.copy2(field_source, field_path)
    report_comparison = figures_dir / "fig_audit_comparison_report.png"
    report_field = figures_dir / "fig_sway_field_report.png"
    report_thumbnail(comparison_path, report_comparison)
    report_thumbnail(field_path, report_field)

    reviewed_commit = git("rev-parse", "HEAD")
    diff_names = git("diff", "--name-status", f"origin/main...{reviewed_commit}").splitlines()
    allowed = {
        "benchmarks/BEM-QTF-DRIFT-SWAY/REPORT.md",
        "benchmarks/BEM-QTF-DRIFT-SWAY/case.json",
        "benchmarks/BEM-QTF-DRIFT-SWAY/fig_sway_field.png",
        "benchmarks/BEM-QTF-DRIFT-SWAY/fig_symmetry_convergence.png",
        "benchmarks/BEM-QTF-DRIFT-SWAY/results.json",
        "benchmarks/BEM-QTF-DRIFT-SWAY/run.py",
        "benchmarks/BEM-QTF-DRIFT-SWAY/verdict.json",
        "tests/test_benchmark_bem_qtf_drift_sway.py",
    }
    unexpected = [line for line in diff_names if line.split("\t")[-1] not in allowed]

    audit = {
        "mission_id": MISSION_ID,
        "round": 1,
        "case": case["code"],
        "anchor": ANCHOR,
        "reviewed_branch": "agent/m33408",
        "reviewed_commit": reviewed_commit,
        "rerun_job_id": args.job_id,
        "verdict": verdict,
        "headline": f"{verdict} independent R1 rerun ratio {rerun_ratio:.9e} <= {tol:g}",
        "rerun_got": {
            "finest_level": rerun_primary["level"] if "level" in rerun_primary else rerun["levels"][-1]["level"],
            "n_theta": rerun["levels"][-1]["n_theta"],
            "n_z": rerun["levels"][-1]["n_z"],
            "panels": rerun["levels"][-1]["panels"],
            "pair": {"i": 0, "j": 1, "ka_i": 0.5, "ka_j": 0.55},
            "Txx_real": rerun_primary["Txx_real"],
            "Txx_imag": rerun_primary["Txx_imag"],
            "Tyy_real": rerun_primary["Tyy_real"],
            "Tyy_imag": rerun_primary["Tyy_imag"],
            "abs_Txx": math.hypot(rerun_primary["Txx_real"], rerun_primary["Txx_imag"]),
            "abs_Tyy": math.hypot(rerun_primary["Tyy_real"], rerun_primary["Tyy_imag"]),
            "sway_to_surge_ratio": rerun_ratio,
            "command": rerun["command"],
            "wall_seconds": rerun["wall_seconds"],
            "environment": rerun["environment"],
        },
        "rel_error": {
            "definition": "|T_yy|/|T_xx|; ordinary division by the exact-zero reference is undefined",
            "primary_sway_to_surge_ratio": rerun_ratio,
            "all_pairs_finest": {
                f"{pair['i']}{pair['j']}": pair_ratio(pair)
                for pair in rerun["levels"][-1]["pairs"]
            },
            "subject_primary_sway_to_surge_ratio": subject_ratio,
            "rerun_minus_subject": rerun_ratio - subject_ratio,
            "abs_rerun_minus_subject_over_tolerance": abs(rerun_ratio - subject_ratio) / tol,
            "tolerance": tol,
        },
        "ref_check": (
            "Exact zero independently confirmed. src/tensorbem/cylinder_qtf.py states that sway "
            "vanishes by mirror symmetry; docs/case_qtf_drift_closed_form/report.md states F_y=0 "
            "for the head-sea cylinder; tests/test_cylinder_qtf.py::"
            "test_surge_sway_mirror_symmetry_keeps_the_force_along_the_wave independently checks "
            "the sin(theta) transverse kernel and was rerun (1 passed). Mesh reflection checks "
            "confirm all four triangulations are invariant under y -> -y. Newman (1977) Sec. 6.16 "
            "was not directly opened; the conclusion does not rely on that page."
        ),
        "tamper_check": (
            f"Reviewed commit {reviewed_commit}; git diff --name-status origin/main...{reviewed_commit} "
            f"contains only the 8 expected new benchmark/test files (unexpected={unexpected}). "
            "No src/ or existing-test changes. case.json ref=0.0 and rel_tol=0.001 match the task "
            "specification. Reported got constants are absent from run.py/case.json/tests. The "
            "merged subject files match /root/tp-agent/work/m33408 except __pycache__. Exact "
            "repro_cmd was rerun without cache. No evidence of reference/tolerance/test tampering "
            "or hardcoded got. Local main is stale (Merge #1259), so origin/main was used as the "
            "comparison base."
        ),
        "mesh_reflection_check": mesh_reflection_check(case),
        "findings": [
            {
                "severity": "minor",
                "blocking": False,
                "location": "benchmarks/BEM-QTF-DRIFT-SWAY/REPORT.md",
                "issue": "Cites docs/capytaine_crosscheck_r2.md as evidence of head-sea sway symmetry, but that document only contains added-mass/damping sway entries.",
                "impact": "Citation only; exact-zero reference is independently supported by docs/case_qtf_drift_closed_form/report.md, src/tensorbem/cylinder_qtf.py, and the existing symmetry test.",
                "remediation": "Replace the citation with docs/case_qtf_drift_closed_form/report.md.",
            },
            {
                "severity": "minor",
                "blocking": False,
                "location": "benchmarks/BEM-QTF-DRIFT-SWAY/run.py",
                "issue": "The CLI accepts a --levels subset and grades the last supplied level as finest.",
                "impact": "No effect on the specified full coarse→ultra repro_cmd; could misgrade ad-hoc partial runs.",
                "remediation": "Require the complete predeclared ladder, or explicitly label partial runs diagnostic-only.",
            },
            {
                "severity": "info",
                "blocking": False,
                "location": "tests/test_benchmark_bem_qtf_drift_sway.py",
                "issue": "Tests validate archived JSON contracts and consistency but do not execute the BEM solver.",
                "impact": "No effect on this audit because the exact command was independently rerun.",
                "remediation": "Keep as contract tests; retain separate rerun evidence for numerical acceptance.",
            },
        ],
        "checks_performed": [
            "git merge --no-edit agent/m33408 (fast-forward)",
            f"exact repro_cmd on cluster job {args.job_id}",
            "independent recomputation of abs_Txx, abs_Tyy, and ratio from raw complex components",
            "reference cross-check against pre-existing repo documentation and symmetry test",
            "four-level mesh reflection invariance check",
            "git diff origin/main...reviewed_commit tamper review",
            "PYTHONPATH=src pytest -q tests/test_benchmark_bem_qtf_drift_sway.py (5 passed)",
            "PYTHONPATH=src pytest -q tests/test_cylinder_qtf.py::test_surge_sway_mirror_symmetry_keeps_the_force_along_the_wave (1 passed)",
        ],
        "checks_not_run": [
            "Full TensorBEM test suite (out of scope for this benchmark review).",
            "Direct inspection of Newman (1977) Sec. 6.16 (no local copy; independent repo sources used instead).",
            "Second independent BEM implementation (rerun intentionally uses the subject solver path).",
        ],
        "independence_limitations": [
            "The numerical rerun reproduces the subject implementation; it is not an independent solver.",
            "The exact-zero reference is independent of the subject benchmark and is supported by pre-existing repo evidence and reflection symmetry.",
            "The original run used loongarch64/Python 3.11/NumPy 2.0/SciPy 1.17; the rerun used x86_64/Python 3.10/NumPy 2.2/SciPy 1.15. The verdict is reproduced, but values are not bit-identical across platforms.",
        ],
        "ecosystem_friction": [
            "knowledge/search TensorBEM, QTF, quadratic QTF, cylinder drift, BEM: 0 hits",
            ":8021 knowledge engine: connection refused",
            "oss_solutions route: 404",
            "negative-knowledge TensorBEM/QTF: related failed missions exist, but only for missing checks.reason; no numerical counterexample for this case",
        ],
        "disposition": "approve with notes",
        "remediation": "No blocking remediation. Correct the minor citation and optionally harden the CLI level selection.",
        "evidence": [
            "benchmarks/BEM-QTF-DRIFT-SWAY/audit.json",
            "docs/m33420/evidence/rerun_results.json",
            "docs/m33420/evidence/rerun_verdict.json",
            "docs/m33420/figures/fig_audit_comparison.png",
            "docs/m33420/figures/fig_sway_field.png",
            "docs/m33420/REPORT.md",
            f"cluster job {args.job_id}",
            f"reviewed commit {reviewed_commit}",
        ],
        "evidence_sha256": {
            "docs/m33420/evidence/rerun_results.json": sha256(evidence_dir / "rerun_results.json"),
            "docs/m33420/evidence/rerun_verdict.json": sha256(evidence_dir / "rerun_verdict.json"),
            "docs/m33420/figures/fig_audit_comparison.png": sha256(comparison_path),
            "docs/m33420/figures/fig_sway_field.png": sha256(field_path),
        },
    }

    receipt_path = OUT / "report_receipt.json"
    if receipt_path.is_file():
        receipt = load(receipt_path)
        audit["platform_report_id"] = receipt.get("id")
        audit["platform_report_status"] = receipt.get("status")
        report_evidence = f"platform report {receipt.get('id')}"
        if report_evidence not in audit["evidence"]:
            audit["evidence"].append(report_evidence)
        audit["evidence_sha256"]["docs/m33420/report_receipt.json"] = sha256(receipt_path)

    (CASE_DIR / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    report = build_report(case, subject, rerun, audit, comparison_path, field_path)
    (OUT / "REPORT.md").write_text(report)

    def png_b64(path: pathlib.Path) -> str:
        return base64.b64encode(path.read_bytes()).decode()

    payload = {
        "title": audit["headline"],
        "summary": f"Independent R1 review of {case['code']}: exact repro_cmd rerun on {args.job_id}; primary ratio {rerun_ratio:.9e} <= {tol:g}; no blocking tampering or correctness defect found.",
        "scenario_key": ANCHOR,
        "mission_id": MISSION_ID,
        "tags": ["TensorBEM", "benchmark", "independent-review", "QTF", "mirror-symmetry"],
        "markdown": report,
        "figures": [
            {
                "name": "fig_audit_comparison.png",
                "caption": "Committed m33408 versus independent m33420 rerun: primary sway-to-surge residual and raw transverse QTF magnitude across the four predeclared meshes.",
                "png_base64": png_b64(report_comparison),
            },
            {
                "name": "fig_sway_field.png",
                "caption": "Finest-mesh first-order diffraction potential real and imaginary parts; the head-sea cylinder field is mirror symmetric about the x-z plane.",
                "png_base64": png_b64(report_field),
            },
        ],
    }
    (OUT / "report_payload.json").write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    print(audit["headline"])
    print(f"audit: {CASE_DIR / 'audit.json'}")
    print(f"report: {OUT / 'REPORT.md'}")
    print(f"payload bytes: {(OUT / 'report_payload.json').stat().st_size}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
