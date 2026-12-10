#!/usr/bin/env python3
"""Independent-axis + sensitivity study for BEM-HULME-HEMISPHERE-LOWKA (m31302).

The graded case driver (``run.py``) answers "does the TensorBEM solver agree
with the Hulme (1982) wave-free multipole reference to 5 % on the declared
mesh?".  This script supplies the axes that make that answer *attributable*:

S1 ``capytaine``  -- third-party axis.  capytaine 3.1 (Delhommeau Green
    function, Hess-Smith panels) shares no line of code with TensorBEM *and*
    no line with the in-repo multipole series, so it can referee both sides
    of the comparison.  Run on the same wetted triangles and the same
    non-dimensionalisation, with its own 256 -> 1024 panel ladder.
S2 ``ladder``     -- discretisation sensitivity of the solver itself
    (256 -> 1024 -> 4096 constant panels) at the two ends of the declared
    band, so that "the 1024-panel rung is converged" is measured, not
    inferred.
S3 ``figures``    -- the comparison curves and the field plot of the report.

Every number is written to ``study_m31302.json``; nothing is typed by hand.

Usage (each stage is independently runnable)::

    PYTHONPATH=src python3 TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/study_m31302.py \
        --stage capytaine --out TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _cand in (REPO_ROOT / "TensorBEM" / "src", REPO_ROOT / "src"):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from tensorbem.analytic import hulme_hemisphere_radiation
from tensorbem.free_surface_solver3d import (
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh

RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
NABLA = 2.0 * math.pi * RADIUS**3 / 3.0
KA_VALUES = (0.05, 0.1, 0.2, 0.5)
REF_TERMS = 144
REF_QUAD_ORDER = 288
REL_TOL = 0.05
RIGID_LID_REF = 0.8309541475908423
LADDER_KA = (0.05, 0.5)
LADDER_SUBDIVISIONS = (3, 4, 5)   # 256, 1024, 4096 panels
CPTY_SUBDIVISIONS = (3, 4)         # 256, 1024 panels (referee self-convergence)


def _reference(ka: float, n_terms: int = REF_TERMS) -> dict[str, float]:
    ref = hulme_hemisphere_radiation(
        ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY,
        n_terms=n_terms, quad_order=max(2 * n_terms, REF_QUAD_ORDER),
    )
    return {
        "A11_dimless": float(ref.surge_added_mass_dimless),
        "A33_dimless": float(ref.heave_added_mass_dimless),
    }


def _tensorbem_cell(ka: float, subdivisions: int) -> dict[str, Any]:
    mesh = hemisphere_hull_mesh(subdivisions=subdivisions, radius=RADIUS)
    nu = ka / RADIUS
    t0 = time.time()
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(
        mesh, nu, modes=(0, 2), density=DENSITY, gravity=GRAVITY, operators=ops
    )
    norm = DENSITY * NABLA
    ref = _reference(ka)
    out = {
        "ka": float(ka),
        "subdivisions": int(subdivisions),
        "panels": int(mesh.panel_count),
        "nu": float(nu),
        "condition_number": float(ops.condition_number),
        "relative_residual": float(rad.relative_residual),
        "A11_dimless": float(rad.added_mass[0, 0]) / norm,
        "A33_dimless": float(rad.added_mass[1, 1]) / norm,
        "reference": ref,
        "wall_seconds": time.time() - t0,
    }
    for q in ("A11", "A33"):
        out[f"err_{q}"] = abs(out[f"{q}_dimless"] - ref[f"{q}_dimless"]) / abs(
            ref[f"{q}_dimless"]
        )
    return out


# ---------------------------------------------------------------- S1 capytaine
def _capytaine_body(subdivisions: int):
    import capytaine as cpt

    mesh = hemisphere_hull_mesh(subdivisions, radius=RADIUS)
    surface = cpt.Mesh(
        vertices=np.asarray(mesh.vertices, dtype=float),
        faces=np.asarray(mesh.faces, dtype=np.int64),
    )
    body = cpt.FloatingBody(
        mesh=surface, dofs=cpt.rigid_body_dofs(rotation_center=(0.0, 0.0, 0.0))
    )
    return body, int(mesh.faces.shape[0])


def capytaine_radiation(subdivisions: int, ka: float) -> dict[str, Any]:
    import capytaine as cpt

    body, panels = _capytaine_body(subdivisions)
    solver = cpt.BEMSolver()
    omega = math.sqrt(GRAVITY * ka / RADIUS)
    out: dict[str, Any] = {"panels": panels, "subdivisions": int(subdivisions)}
    t0 = time.time()
    for dof, key in (("Surge", "A11"), ("Heave", "A33")):
        problem = cpt.RadiationProblem(
            body=body, wavenumber=ka / RADIUS, water_depth=math.inf,
            radiating_dof=dof, rho=DENSITY, g=GRAVITY,
        )
        result = solver.solve(problem)
        out[key] = float(result.added_mass[dof]) / (DENSITY * NABLA)
    out["seconds"] = time.time() - t0
    try:
        out["first_irregular_ka"] = float(body.first_irregular_frequency_estimate)
    except Exception:
        pass
    return out


def stage_capytaine(ka_values: tuple[float, ...] = KA_VALUES) -> dict[str, Any]:
    import importlib

    try:
        cpt = importlib.import_module("capytaine")
        version = getattr(cpt, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover
        return {"available": False, "reason": f"capytaine import failed: {exc}"}
    rows: list[dict[str, Any]] = []
    for ka in ka_values:
        ref = _reference(ka)
        entry: dict[str, Any] = {"ka": float(ka), "reference": ref}
        for subdivisions in CPTY_SUBDIVISIONS:
            got = capytaine_radiation(subdivisions, ka)
            got["err_A11"] = abs(got["A11"] - ref["A11_dimless"]) / abs(ref["A11_dimless"])
            got["err_A33"] = abs(got["A33"] - ref["A33_dimless"]) / abs(ref["A33_dimless"])
            entry[f"subdivisions_{subdivisions}"] = got
        a = entry[f"subdivisions_{CPTY_SUBDIVISIONS[0]}"]
        b = entry[f"subdivisions_{CPTY_SUBDIVISIONS[1]}"]
        entry["referee_drift_A11"] = abs(b["A11"] - a["A11"]) / abs(b["A11"])
        entry["referee_drift_A33"] = abs(b["A33"] - a["A33"]) / abs(b["A33"])
        entry["referee_drift_worst"] = max(entry["referee_drift_A11"], entry["referee_drift_A33"])
        rows.append(entry)
        print(f"  [capytaine] ka={ka:<5g} 256pan A11={a['A11']:.6f} A33={a['A33']:.6f} | "
              f"1024pan A11={b['A11']:.6f} A33={b['A33']:.6f} | "
              f"ref A11={ref['A11_dimless']:.6f} A33={ref['A33_dimless']:.6f} | "
              f"drift={entry['referee_drift_worst']:.3%}", flush=True)
    worst_ref = max(
        max(abs(entry[f"subdivisions_{CPTY_SUBDIVISIONS[1]}"][q] - entry["reference"][f"{q}_dimless"])
            / abs(entry["reference"][f"{q}_dimless"]) for q in ("A11", "A33"))
        for entry in rows
    )
    return {
        "available": True,
        "capytaine_version": version,
        "rows": rows,
        "worst_err_vs_reference_fine_rung": float(worst_ref),
    }


# ------------------------------------------------------------------ S2 ladder
def stage_ladder() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for ka in LADDER_KA:
        for subdivisions in LADDER_SUBDIVISIONS:
            cell = _tensorbem_cell(ka, subdivisions)
            rows.append(cell)
            print(f"  [ladder] ka={ka:<5g} panels={cell['panels']:<5d} "
                  f"A11 err {cell['err_A11']:.3%} A33 err {cell['err_A33']:.3%} "
                  f"[{cell['wall_seconds']:.0f}s]", flush=True)
    return {"rows": rows, "ladder_ka": list(LADDER_KA),
            "ladder_subdivisions": list(LADDER_SUBDIVISIONS)}


# ----------------------------------------------------------------- S3 figures
def _load(out_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for name in ("results.json", "study_m31302.json"):
        path = out_dir / name
        if path.exists():
            data[name] = json.loads(path.read_text(encoding="utf-8"))
    return data


def stage_figures(out_dir: Path, only_field: bool = False) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    data = _load(out_dir)
    if "results.json" not in data:
        raise SystemExit("results.json missing: run run.py first")
    res = data["results.json"]
    study = data.get("study_m31302.json", {})
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    cells = res["cells"]
    ka_axis = np.linspace(0.02, 0.6, 40)
    ref_curve = {q: np.array([_reference(float(k))[f"{q}_dimless"] for k in ka_axis])
                 for q in ("A11", "A33")}

    # --- figure 1: coefficient vs ka, fixed vs legacy driver -------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=72)
    for ax, q in zip(axes, ("A11", "A33")):
        ax.plot(ka_axis, ref_curve[q], "-", color="k", lw=1.6, label="Hulme (1982) multipole series")
        got = [c[f"{q}_dimless"] for c in cells]
        ax.plot([c["ka"] for c in cells], got, "o-", color="#1f77b4", ms=5,
                label="TensorBEM 1024 panels (fixed nu = ka/a)")
        leg = res.get("legacy_nu_arm", [])
        if leg:
            ax.plot([c["ka"] for c in leg], [c[f"{q}_dimless"] for c in leg], "s--",
                    color="#d62728", ms=5, label="legacy driver (nu = ka^2, m30601)")
        rel = np.array([c[f"err_{q}"] for c in cells])
        band = 0.05 * np.array([c["reference"][f"{q}_dimless"] for c in cells])
        gotv = np.array(got)
        ax.fill_between([c["ka"] for c in cells], gotv - band, gotv + band,
                        color="#1f77b4", alpha=0.18, label="±5 % band (got)")
        ax.set_xlabel("ka = k a")
        ax.set_ylabel(f"{q}/(rho nabla)")
        ax.set_title(f"{q}: solver vs Hulme series")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Floating hemisphere radiation, TensorBEM vs Hulme (1982) "
                 "(low-ka anchor BEM-HULME-HEMISPHERE-LOWKA)", fontsize=9)
    fig.tight_layout()
    p = fig_dir / "fig1_coefficients_vs_ka.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p))

    # --- figure 2: error vs ka with the 5 % gate -------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=72)
    for ax, q in zip(axes, ("A11", "A33")):
        for sub, style in ((3, "o-"), (4, "s-")):
            rows = [c for c in res.get("coarse_cells", []) if c["subdivisions"] == sub]
            rows += [c for c in cells if c["subdivisions"] == sub]
            if not rows:
                continue
            ax.plot([c["ka"] for c in rows], [100 * c[f"err_{q}"] for c in rows], style,
                    ms=4, color="#1f77b4" if sub == 4 else "#7fb3d5",
                    label=f"TensorBEM {4 * 4 ** sub} panels")
        for row in study.get("ladder", {}).get("rows", []):
            if row["subdivisions"] == 5:
                ax.plot([row["ka"]], [100 * row[f"err_{q}"]], "^", color="#2e7d32",
                        ms=6, label="TensorBEM 4096 panels")
        for entry in study.get("capytaine", {}).get("rows", []):
            got = entry.get(f"subdivisions_{CPTY_SUBDIVISIONS[1]}", {})
            if got:
                ax.plot([entry["ka"]], [100 * got[f"err_{q}"]], "d", color="#e07b00",
                        ms=6, label="capytaine 1024 panels (3rd party)")
        leg = res.get("legacy_nu_arm", [])
        if leg:
            ax.plot([c["ka"] for c in leg], [100 * c[f"err_{q}"] for c in leg], "x--",
                    color="#d62728", ms=6, label="legacy driver (nu = ka^2)")
        ax.axhline(5.0, color="k", ls=":", lw=1.2, label="5 % gate")
        ax.set_yscale("log")
        ax.set_xlabel("ka = k a")
        ax.set_ylabel(f"|rel err| of {q} [%]")
        ax.set_title(f"{q}: error against the Hulme series")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5, loc="best")
    fig.suptitle("Error budget of the low-ka hemisphere radiation anchor", fontsize=9)
    fig.tight_layout()
    p = fig_dir / "fig2_error_budget.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p))

    # --- figure 3: ka -> 0 endpoint -------------------------------------
    probe = res.get("zero_ka_probe", [])
    fig, ax = plt.subplots(figsize=(4.8, 3.3), dpi=85)
    ka_p = np.array([p["ka"] for p in probe])
    a33_p = np.array([p["A33_dimless"] for p in probe])
    if ka_p.size:
        ax.plot(ka_p, a33_p, "o-", color="#1f77b4", label="TensorBEM solver (256 panels)")
    ka_r = np.array([0.001, 0.005, 0.01, 0.02, 0.05])
    a33_r = np.array([_reference(float(k))["A33_dimless"] for k in ka_r])
    ax.plot(ka_r, a33_r, "s--", color="k", ms=4, label="Hulme multipole series")
    ax.axhline(RIGID_LID_REF, color="#2e7d32", lw=1.4,
               label="even-mode rigid-lid series 0.830954")
    ax.axhline(8.0 / 9.0, color="#d62728", lw=1.2, ls="--",
               label="8/9 = 0.8889 (spec figure of m30601, refuted)")
    ax.set_xscale("log")
    ax.set_xlabel("ka = k a")
    ax.set_ylabel("A33/(rho nabla)")
    ax.set_title("Zero-frequency endpoint of the floating hemisphere")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    p = fig_dir / "fig3_zero_frequency_endpoint.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p))

    # --- figure 4: field (heave radiation potential on the wetted body) --
    if only_field:
        return _figure_field(out_dir)
    return written


def _figure_field(out_dir: Path) -> list[str]:
    """Field plot: the heave radiation potential on the wetted hemisphere."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mesh = hemisphere_hull_mesh(subdivisions=4, radius=RADIUS)
    nu = 0.05 / RADIUS
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(mesh, nu, modes=(0, 2), density=DENSITY, gravity=GRAVITY,
                             operators=ops)
    phi_heave = np.asarray(rad.potentials)[:, 1]
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    fig = plt.figure(figsize=(5.0, 4.1), dpi=68)
    ax = fig.add_subplot(111, projection="3d")
    norm = Normalize(vmin=0.0, vmax=float(np.abs(phi_heave).max()))
    surf = ax.plot_trisurf(
        verts[:, 0], verts[:, 1], verts[:, 2], triangles=faces,
        linewidth=0, antialiased=True, shade=False, alpha=0.98,
    )
    surf.set_array(norm(np.abs(phi_heave)))
    surf.set_cmap("viridis")
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("|heave radiation potential| on the wetted hemisphere\n"
                 "(ka = 0.05, 1024 panels, TensorBEM)", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    fig.colorbar(sm, ax=ax, shrink=0.6, label="|phi| [m]")
    fig.tight_layout()
    p = fig_dir / "fig4_heave_potential_field.png"
    fig.savefig(p)
    plt.close(fig)
    return [str(p)]


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA")
    ap.add_argument("--stage", default="all",
                    choices=["all", "evidence", "capytaine", "ladder", "figures", "field"])
    ap.add_argument("--ka", nargs="+", type=float, default=None,
                    help="restrict the capytaine/ladder stages to these ka values")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    study_path = out_dir / "study_m31302.json"
    study: dict[str, Any] = {}
    if study_path.exists():
        study = json.loads(study_path.read_text(encoding="utf-8"))
    study.setdefault("environment", {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host": platform.node(),
        "machine": platform.machine(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    study.setdefault("constants", {
        "radius_m": RADIUS, "density_kg_m3": DENSITY, "gravity_m_s2": GRAVITY,
        "nabla_exact_m3": NABLA, "rel_tol": REL_TOL, "ref_n_terms": REF_TERMS,
        "rigid_lid_even_mode_series": RIGID_LID_REF,
    })

    def _flush() -> None:
        study_path.write_text(
            json.dumps(study, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[study] wrote {study_path}", flush=True)

    if args.stage in ("all", "evidence", "capytaine"):
        print("[stage] capytaine third-party axis", flush=True)
        try:
            fresh = stage_capytaine(tuple(args.ka) if args.ka else KA_VALUES)
        except Exception as exc:  # a failing referee cell must not eat the run
            fresh = {"available": True, "error": f"{type(exc).__name__}: {exc}"}
        if "rows" in fresh:  # merge with the rows of the other chunks
            merged = {float(r["ka"]): r for r in study.get("capytaine", {}).get("rows", [])}
            for r in fresh["rows"]:
                merged[float(r["ka"])] = r
            fresh["rows"] = [merged[k] for k in sorted(merged)]
        study["capytaine"] = fresh
        _flush()
    if args.stage in ("all", "evidence", "ladder"):
        print("[stage] mesh ladder (256/1024/4096)", flush=True)
        rows: list[dict[str, Any]] = list(study.get("ladder", {}).get("rows", []))
        done = {(r["ka"], r["panels"]) for r in rows}
        for ka in (tuple(args.ka) if args.ka else LADDER_KA):
            for subdivisions in LADDER_SUBDIVISIONS:
                if (ka, 4 * 4 ** subdivisions) in done:
                    continue
                try:
                    cell = _tensorbem_cell(ka, subdivisions)
                except Exception as exc:  # keep the rung, record the failure
                    cell = {"ka": float(ka), "subdivisions": int(subdivisions),
                            "panels": 4 * 4 ** subdivisions, "error":
                            f"{type(exc).__name__}: {exc}"}
                rows.append(cell)
                study["ladder"] = {
                    "rows": rows,
                    "ladder_ka": list(LADDER_KA),
                    "ladder_subdivisions": list(LADDER_SUBDIVISIONS),
                    # keep a hand-written note (e.g. why the 4096 rung is missing)
                    **{k: v for k, v in study.get("ladder", {}).items()
                       if k not in ("rows", "ladder_ka", "ladder_subdivisions")},
                }
                _flush()
                if "error" in cell:
                    print(f"  [ladder] ka={ka:<5g} panels={cell['panels']:<5d} FAILED: "
                          f"{cell['error']}", flush=True)
                else:
                    print(f"  [ladder] ka={ka:<5g} panels={cell['panels']:<5d} "
                          f"A11 err {cell['err_A11']:.3%} A33 err {cell['err_A33']:.3%}",
                          flush=True)
    _flush()
    if args.stage in ("all", "figures"):
        print("[stage] figures")
        for p in stage_figures(out_dir):
            print(f"  figure {p}")
    if args.stage == "field":
        print("[stage] field figure")
        for p in stage_figures(out_dir, only_field=True):
            print(f"  figure {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
