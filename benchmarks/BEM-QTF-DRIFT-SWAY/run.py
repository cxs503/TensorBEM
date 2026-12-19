#!/usr/bin/env python3
"""BEM-QTF-DRIFT-SWAY: reproducible head-sea sway-symmetry benchmark.

The case reuses TensorBEM's production panel-BEM path:

    solve_diffraction_3d -> quadratic_qtf(modes="horizontal")

and grades the exact mirror-symmetry invariant

    r_01 = |T_yy(ka=0.5, ka'=0.55)| / |T_xx(ka=0.5, ka'=0.55)|

at the finest specified mesh.  The reference ratio is exactly zero, so the
ordinary relative error |got-ref|/|ref| is undefined.  The case specification
therefore defines the normalized residual r_01 itself as the graded error.

Usage:
    PYTHONPATH=src python3 benchmarks/BEM-QTF-DRIFT-SWAY/run.py \
        --ka 0.5 0.55 --levels coarse medium fine ultra

Outputs (all numbers are written by this program, never hand-copied):
    results.json, verdict.json, REPORT.md,
    fig_symmetry_convergence.png, fig_sway_field.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import pickle
import shlex
import sys
import time
from datetime import datetime, timezone

import numpy as np

from tensorbem.drift import bottom_mounted_cylinder_mesh
from tensorbem.free_surface_solver3d import solve_diffraction_3d
from tensorbem.qtf_drift import quadratic_qtf

HERE = pathlib.Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
LEVEL_NAMES = ("coarse", "medium", "fine", "ultra")
LEVELS = {
    name: (int(pair[0]), int(pair[1]))
    for name, pair in zip(LEVEL_NAMES, P["mesh_levels"])
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cache_path(cache: pathlib.Path, level: str, ka: float) -> pathlib.Path:
    signature = {
        "code": CASE["code"],
        "level": level,
        "ka": ka,
        "radius": P["radius_m"],
        "depth_factor": P["depth_factor"],
        "growth": P["mesh_growth"],
        "gravity": P["gravity_m_s2"],
        "density": P["density_kg_m3"],
        "wave_angle": P["wave_angle_deg"],
    }
    digest = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()[:16]
    return cache / f"{level}_ka{ka:.8f}_{digest}.npz"


def _diffraction(
    mesh,
    ka: float,
    *,
    level: str,
    cache: pathlib.Path | None,
):
    """Solve one first-order problem, optionally using a parameter-keyed cache."""
    from tensorbem.free_surface_solver3d import solve_diffraction_3d

    path = _cache_path(cache, level, ka) if cache is not None else None
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as data:
            return pickle.loads(data["result"].tobytes()), True
    result = solve_diffraction_3d(
        mesh,
        ka / float(P["radius_m"]),
        wave_angle=float(P["wave_angle_deg"]),
        density=float(P["density_kg_m3"]),
        gravity=float(P["gravity_m_s2"]),
    )
    if path is not None:
        cache.mkdir(parents=True, exist_ok=True)
        raw = pickle.dumps(result)
        np.savez_compressed(path, result=np.frombuffer(raw, dtype=np.uint8))
    return result, False


def run_level(
    level: str,
    ka_pair: tuple[float, float],
    *,
    cache: pathlib.Path | None = None,
    verbose: bool = True,
):
    """Run both diffraction solves and the full 2x2 horizontal QTF at one mesh."""
    n_theta, n_z = LEVELS[level]
    radius = float(P["radius_m"])
    depth = float(P["depth_factor"]) / min(ka_pair) * radius
    mesh = bottom_mounted_cylinder_mesh(
        radius,
        depth,
        n_theta=n_theta,
        n_z=n_z,
        growth=float(P["mesh_growth"]),
    )

    started = time.perf_counter()
    diffraction = []
    cache_hits = []
    for ka in ka_pair:
        result, hit = _diffraction(
            mesh, ka, level=level, cache=cache
        )
        diffraction.append(result)
        cache_hits.append(hit)
    qtf = quadratic_qtf(
        mesh,
        np.asarray(ka_pair, dtype=float) / radius,
        wave_angle=float(P["wave_angle_deg"]),
        density=float(P["density_kg_m3"]),
        gravity=float(P["gravity_m_s2"]),
        diffraction_results=diffraction,
        modes="horizontal",
    )
    elapsed = time.perf_counter() - started

    matrix = np.asarray(qtf.matrix, dtype=np.complex128)
    if matrix.shape != (2, 2, 2):
        raise RuntimeError(
            f"unexpected QTF matrix shape {matrix.shape}; expected (2, 2, 2)"
        )

    pairs = []
    for i in range(2):
        for j in range(2):
            surge = complex(matrix[i, j, 0])
            sway = complex(matrix[i, j, 1])
            surge_abs = float(abs(surge))
            sway_abs = float(abs(sway))
            if not math.isfinite(surge_abs) or surge_abs <= 0.0:
                raise RuntimeError(
                    f"nonpositive or nonfinite surge control at ({i},{j}): {surge_abs}"
                )
            ratio = sway_abs / surge_abs
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "ka_i": float(ka_pair[i]),
                    "ka_j": float(ka_pair[j]),
                    "Txx_real": surge.real,
                    "Txx_imag": surge.imag,
                    "Tyy_real": sway.real,
                    "Tyy_imag": sway.imag,
                    "abs_Txx": surge_abs,
                    "abs_Tyy": sway_abs,
                    "sway_to_surge_ratio": float(ratio),
                    "within_tolerance": bool(
                        ratio <= float(CASE["tolerance"]["rel_tol"])
                    ),
                }
            )

    primary = pairs[1]  # (i,j)=(0,1), the quantity fixed by the case specification
    record = {
        "level": level,
        "n_theta": n_theta,
        "n_z": n_z,
        "panels": int(mesh.panel_count),
        "depth_m": float(depth),
        "kH_primary": float(min(ka_pair) / radius * depth),
        "ka": [float(ka_pair[0]), float(ka_pair[1])],
        "solve_seconds_total": float(elapsed),
        "cache_hits": cache_hits,
        "diffraction": [
            {
                "ka": float(ka),
                "relative_residual": float(res.relative_residual),
                "condition_number": float(res.condition_number),
                "solve_method": str(res.solve_method),
            }
            for ka, res in zip(ka_pair, diffraction)
        ],
        "pairs": pairs,
        "primary_sway_to_surge_ratio": float(primary["sway_to_surge_ratio"]),
        "max_sway_to_surge_ratio": float(
            max(p["sway_to_surge_ratio"] for p in pairs)
        ),
    }
    if verbose:
        print(
            f"[{level}] panels={record['panels']} depth={depth:.6g} m "
            f"time={elapsed:.2f}s primary_ratio={record['primary_sway_to_surge_ratio']:.6e}",
            flush=True,
        )
        for pair in pairs:
            print(
                f"  ({pair['i']},{pair['j']}) |Txx|={pair['abs_Txx']:.9e} "
                f"|Tyy|={pair['abs_Tyy']:.9e} ratio={pair['sway_to_surge_ratio']:.6e}",
                flush=True,
            )
    return record, mesh, diffraction


def _environment() -> dict:
    import matplotlib
    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _make_figures(results: dict, mesh, diffraction, out: pathlib.Path) -> list[str]:
    """Create the field map and the exact-zero comparison curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = []
    levels = results["levels"]
    x = np.arange(len(levels))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    markers = ("o", "s", "^", "D")
    for pair_idx, marker in zip((0, 1, 2, 3), markers):
        i, j = divmod(pair_idx, 2)
        values = np.array(
            [level["pairs"][pair_idx]["sway_to_surge_ratio"] for level in levels]
        )
        ax.plot(
            x,
            values,
            marker=marker,
            linewidth=1.4,
            markersize=5,
            label=fr"$r_{{{i}{j}}}=|T_{{yy}}|/|T_{{xx}}|$",
        )
    tol = float(CASE["tolerance"]["rel_tol"])
    ax.axhline(tol, color="crimson", linestyle="--", label=f"tolerance = {tol:g}")
    ax.set_yscale("symlog", linthresh=1.0e-12)
    ax.set_xticks(x, [level["level"] for level in levels])
    ax.set_xlabel("mesh level")
    ax.set_ylabel("normalized sway residual")
    ax.set_title("Head-sea mirror symmetry: sway QTF versus exact zero")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    name = "fig_symmetry_convergence.png"
    fig.savefig(out / name, dpi=170)
    plt.close(fig)
    names.append(name)

    # Piecewise-constant first-order potential on the unwrapped cylinder surface.
    centroids = np.asarray(mesh.centroids)
    theta = np.mod(np.arctan2(centroids[:, 1], centroids[:, 0]), 2.0 * np.pi)
    z = centroids[:, 2]
    phi = np.asarray(diffraction[0].total_potential)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    for ax, values, title in zip(
        axes,
        (phi.real, phi.imag),
        (r"$\Re\,\phi$ at $ka=0.5$", r"$\Im\,\phi$ at $ka=0.5$"),
    ):
        limit = float(np.max(np.abs(values))) or 1.0
        sc = ax.scatter(
            theta,
            z,
            c=values,
            s=18,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_ylabel("z [m]")
        ax.set_title(title)
        ax.grid(True, alpha=0.2)
        for angle in (0.0, np.pi, 2.0 * np.pi):
            ax.axvline(angle, color="black", linestyle=":", linewidth=0.8)
        fig.colorbar(sc, ax=ax, shrink=0.85)
    axes[-1].set_xlabel(r"$\theta$ [rad]; dotted lines are mirror planes")
    fig.suptitle("Mirror-symmetric first-order diffraction field (finest mesh)")
    fig.tight_layout()
    name = "fig_sway_field.png"
    fig.savefig(out / name, dpi=170)
    plt.close(fig)
    names.append(name)
    return names


def _fmt(value: float) -> str:
    return f"{value:.6e}"


def _write_report(results: dict, verdict: dict, out: pathlib.Path) -> None:
    levels = results["levels"]
    finest = levels[-1]
    primary = finest["pairs"][1]
    ratio = float(primary["sway_to_surge_ratio"])
    tol = float(CASE["tolerance"]["rel_tol"])
    passed = verdict["verdict"] == "PASS"
    under_3pct = ratio < 0.03
    mesh_ratios = np.array([level["primary_sway_to_surge_ratio"] for level in levels])
    mesh_diffs = np.diff(mesh_ratios)
    if np.all(mesh_diffs < 0.0):
        mesh_trend = "单调递减"
    elif np.all(mesh_diffs > 0.0):
        mesh_trend = "单调递增"
    else:
        mesh_trend = "非单调"

    lines = [
        f"# {verdict['headline']}",
        "",
        "## 1. 案例介绍与参考值",
        "",
        "本案例检查固定底置垂直圆柱在迎浪（`beta=0 deg`）下的二阶差频 QTF 横向分量 `T_yy`。圆柱、网格和入射波关于 `x-z` 平面（`y -> -y`）镜像对称，压力二次项与水线二次项的横向力必须严格抵消。参考值为精确零，不是有限精度文献表值。",
        "",
        "参考出处：Newman, *Marine Hydrodynamics* (1977), Sec. 6.16 的二阶力对称性；仓内 `docs/capytaine_crosscheck_r2.md` 与既有 QTF 报告亦记录迎浪横向力由对称性消失。核对结果：原值 `0.0`，核对值 `0.0`，无需修正。由于 `|ref|=0`，普通相对误差分母为零；本单按案例预声明使用归一化残差 `r=|T_yy|/|T_xx|` 作为 `rel_error`。",
        "",
        "## 2. 方法与实现",
        "",
        "每个网格级先用 `tensorbem.free_surface_solver3d.solve_diffraction_3d` 求解两个一阶绕射场，再调用 `tensorbem.qtf_drift.quadratic_qtf(modes='horizontal')` 组装 `2x2x2` 复 QTF 矩阵。`matrix[i,j,0]` 为涌浪向 `T_xx`，`matrix[i,j,1]` 为横向 `T_yy`。主判据固定为最细计算级的 `(i,j)=(0,1)`（完整复现时为 `ultra`）；其余频率对仅作诊断，不用于事后放宽或收紧判据。",
        "",
        "实验设计在 `case.json` 中预注册：唯一变化量为网格分辨率；控制半径、密度、重力、波数对、浪角、截断吃水、z 向加密和梯度恢复；固定顺序 coarse→medium→fine→ultra，跑完即停。确定性求解不需要随机化或统计重复，四级网格构成精化序列。",
        "",
        f"计算执行：墙钟时间 {results['wall_seconds']:.1f} s；Python {results['environment']['python']}, NumPy {results['environment']['numpy']}, SciPy {results['environment']['scipy']}, matplotlib {results['environment']['matplotlib']}。逐求解相对残差与条件数见 `results.json`。",
        "",
        "## 3. 参数表",
        "",
        "| 参数 | 值 |",
        "|---|---:|",
        f"| 半径 a | {P['radius_m']} m |",
        f"| 密度 rho | {P['density_kg_m3']} kg/m^3 |",
        f"| 重力 g | {P['gravity_m_s2']} m/s^2 |",
        f"| ka primary / secondary | {P['ka_primary']} / {P['ka_secondary']} |",
        f"| 浪角 beta | {P['wave_angle_deg']} deg |",
        f"| 截断吃水 H | {finest['depth_m']} m (`kH={finest['kH_primary']}`) |",
        f"| z 向几何加密 growth | {P['mesh_growth']} |",
        "| 网格 (n_theta,n_z) | (16,10), (24,14), (34,20), (48,28) |",
        f"| 主判据容差 | {tol}（0.1%） |",
        "",
        "## 4. 计算结果：参考零与 BEM 对照",
        "",
        "| 网格级 | (i,j) | abs(T_xx) [N/m^2] | abs(T_yy) [N/m^2] | r=abs(T_yy)/abs(T_xx) | <= 0.001? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for level in levels:
        for pair in level["pairs"]:
            mark = "PASS" if pair["within_tolerance"] else "FAIL"
            lines.append(
                f"| {level['level']} | ({pair['i']},{pair['j']}) | "
                f"{_fmt(pair['abs_Txx'])} | {_fmt(pair['abs_Tyy'])} | "
                f"{_fmt(pair['sway_to_surge_ratio'])} | {mark} |"
            )
    lines.extend(
        [
            "",
            f"主判据（{finest['level']}, (0,1)）：`r_01={_fmt(ratio)}`，参考 `0`，容差 `{tol}`，判定 **{verdict['verdict']}**。",
            "",
            "## 5. 收敛性与敏感性",
            "",
            "**网格敏感性。** 主判据序列为 "
            + " -> ".join(
                f"{level['level']} {_fmt(level['primary_sway_to_surge_ratio'])}"
                for level in levels
            )
            + f"。该序列{mesh_trend}；四级网格直接显示数值泄漏随精化的变化，不事后选择最好的一级作为判定级。若序列非单调，本单结论仅为守恒门槛通过，不声称严格网格收敛。",
            "",
            f"**频率对敏感性。** {finest['level']} 级四个频率对的归一化横向残差为 "
            + ", ".join(
                f"r_{pair['i']}{pair['j']}={_fmt(pair['sway_to_surge_ratio'])}"
                for pair in finest["pairs"]
            )
            + f"；最大/最小比为 {_fmt(finest['max_sway_to_surge_ratio'] / max(min(p['sway_to_surge_ratio'] for p in finest['pairs']), 1.0e-300))}。该诊断检查非对角顺序与对角项是否同样保持对称。",
            "",
            f"**吃水截断敏感性。** `kH={finest['kH_primary']}`，深水截断的量级为 `exp(-kH)={math.exp(-finest['kH_primary']):.3e}`；它不影响镜像对称性，但限制绝对 QTF 幅值的物理解释。",
            "",
            "## 6. 误差判定、失败模式与工件",
            "",
            f"- 主判据 `r_01` 对精确零的归一化残差：**{_fmt(ratio)}**。",
            f"- 是否 `<3%`：**{'是' if under_3pct else '否'}**；本单更严格的预注册门槛为 `<0.1%`（`1e-3`）。",
            f"- 最终判定：**{verdict['verdict']}**。",
            "",
        ]
    )
    if passed:
        lines.append(
            "失败模式：未观察到超出容差的横向对称泄漏。剩余风险是有限网格、有限吃水和线性求解残差带来的非物理微小分量；本案例不验证未实现的二阶势项。"
        )
    else:
        lines.append(
            f"失败模式：{verdict.get('failure_reason', '主判据超出容差')}。建议先检查网格镜像配对、梯度恢复 stencil 与求解残差，再考虑提高网格分辨率；本单不修改求解器。"
        )
    lines.extend(
        [
            "",
            "工件：`case.json`, `run.py`, `results.json`, `verdict.json`, `REPORT.md`, `fig_symmetry_convergence.png`, `fig_sway_field.png`。",
            "",
            f"一键复现：`{verdict['repro_cmd']}`。",
            "",
            "生态摩擦：开工三查中知识引擎 `:8021` 离线（`engine_offline`），`oss_solutions` 路由在平台 OpenAPI 中不存在（404）；否定知识检索 `TensorBEM`/`QTF` 均 0 命中，知识图谱与仓内文档检索作为回退。该摩擦不改变数值判据。",
            "",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", nargs=2, type=float, default=[P["ka_primary"], P["ka_secondary"]])
    parser.add_argument("--levels", nargs="+", choices=LEVEL_NAMES, default=list(LEVEL_NAMES))
    parser.add_argument("--cache", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=HERE)
    args = parser.parse_args(argv)

    ka_pair = (float(args.ka[0]), float(args.ka[1]))
    if not all(math.isfinite(x) and x > 0.0 for x in ka_pair):
        raise SystemExit("--ka values must be positive and finite")
    if abs(float(P["wave_angle_deg"])) > 1.0e-15:
        raise SystemExit("this symmetry case requires wave_angle_deg=0")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = _utc_now()
    wall_started = time.perf_counter()

    records = []
    finest_mesh = None
    finest_diffraction = None
    for level in args.levels:
        print(f"running {level}", flush=True)
        record, mesh, diffraction = run_level(
            level, ka_pair, cache=args.cache, verbose=True
        )
        records.append(record)
        if level == args.levels[-1]:
            finest_mesh = mesh
            finest_diffraction = diffraction

    finest = records[-1]
    primary = finest["pairs"][1]
    ratio = float(primary["sway_to_surge_ratio"])
    tol = float(CASE["tolerance"]["rel_tol"])
    verdict_word = "PASS" if ratio <= tol else "FAIL"
    headline = (
        f"{verdict_word} sway-to-surge QTF ratio {ratio:.6e} "
        f"{'<=' if verdict_word == 'PASS' else '>'} {tol:g} at {finest['level']} mesh"
    )

    figures = _make_figures(results={"levels": records}, mesh=finest_mesh, diffraction=finest_diffraction, out=out)
    finished = _utc_now()
    wall_seconds = time.perf_counter() - wall_started
    repro_cmd = (
        f"PYTHONPATH=src python3 benchmarks/{CASE['code']}/run.py "
        f"--ka {ka_pair[0]} {ka_pair[1]} --levels {' '.join(args.levels)}"
    )

    results = {
        "case": CASE["code"],
        "mission_id": 33408,
        "round": CASE["round"],
        "started_at_utc": started,
        "finished_at_utc": finished,
        "wall_seconds": float(wall_seconds),
        "environment": _environment(),
        "command": repro_cmd,
        "params": P,
        "reference": {
            "sway_to_surge_ratio": 0.0,
            "abs_Tyy": 0.0,
            "source": CASE["ref"][0]["source"],
            "metric_definition": "rel_error := |T_yy|/|T_xx| because the exact reference is zero",
        },
        "levels": records,
        "finest_level": finest["level"],
        "primary_pair": {"i": 0, "j": 1},
        "primary_sway_to_surge_ratio": ratio,
        "tolerance": CASE["tolerance"],
        "verdict": verdict_word,
        "figures": figures,
    }

    verdict = {
        "mission_id": 33408,
        "round": 1,
        "verdict": verdict_word,
        "headline": headline,
        "ref": {
            "sway_to_surge_ratio": 0.0,
            "abs_Tyy": 0.0,
            "source": CASE["ref"][0]["source"],
        },
        "got": {
            "finest_level": finest["level"],
            "panels": finest["panels"],
            "n_theta": finest["n_theta"],
            "n_z": finest["n_z"],
            "pair": {"i": 0, "j": 1, "ka_i": ka_pair[0], "ka_j": ka_pair[1]},
            "abs_Txx": float(primary["abs_Txx"]),
            "abs_Tyy": float(primary["abs_Tyy"]),
            "Txx_real": float(primary["Txx_real"]),
            "Txx_imag": float(primary["Txx_imag"]),
            "Tyy_real": float(primary["Tyy_real"]),
            "Tyy_imag": float(primary["Tyy_imag"]),
        },
        "rel_error": {
            "primary_sway_to_surge_ratio": ratio,
            "definition": "|T_yy|/|T_xx|; ordinary division by the zero reference is undefined",
            "all_pairs_finest": {
                f"{pair['i']}{pair['j']}": float(pair["sway_to_surge_ratio"])
                for pair in finest["pairs"]
            },
        },
        "tolerance": CASE["tolerance"],
        "repro_cmd": repro_cmd,
        "artifacts": [
            "case.json",
            "run.py",
            "results.json",
            "verdict.json",
            "REPORT.md",
            *figures,
        ],
        "notes": (
            "Reference confirmed unchanged at exact zero by head-sea mirror symmetry. "
            "The graded rel_error is the predeclared normalized residual |T_yy|/|T_xx|, "
            "not a division by zero. Verdict uses only the specified off-diagonal pair "
            "(0,1) at the finest computed mesh; all other pairs are diagnostics. "
            "Scope is the implemented quadratic-pressure plus waterline QTF."
        ),
        "fail_stage": None if verdict_word == "PASS" else "acceptance",
        "failure_reason": None
        if verdict_word == "PASS"
        else f"sway-to-surge ratio {ratio:.6e} exceeds {tol:g} at {finest['level']}",
    }

    (out / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    _write_report(results, verdict, out)
    print(headline, flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
