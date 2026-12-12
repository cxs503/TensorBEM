#!/usr/bin/env python3
"""Run the BEM-WAVE-FLUME-TRANSFER benchmark case (one-click reproduce).

Case
----
Vertical piston wavemaker in a constant-depth flume (``h = 1 m``).  The
transfer function ``H/S`` (progressive-wave height per unit stroke) is computed
at ``omega = 1, 2, 3, 4, 5 rad/s`` by the TensorBEM boundary-element solver and
compared with the Biesel-Havelock closed form.

    python3 benchmarks/BEM-WAVE-FLUME-TRANSFER/run.py

Outputs (next to this file): ``results.json`` (every number, zero hand-copy),
``verdict.json`` (PASS/FAIL against the anchor tolerance).  Figures are written
to ``docs/m31572/`` (see ``--figures-dir``).

Protocol (predeclared before any result was inspected)
------------------------------------------------------
* Reference audit: the closed form is re-derived by four independent routes
  (library closed form, independent closed form + independent dispersion
  bisection, library dispersion + independent closed form, and the full
  eigenfunction field with evanescent modes).  Audit gate: the four routes must
  agree to <= 1e-12.
* Baseline/control: the analytic route; mesh replication {8, 16, 32, 64}
  panels; measurement replication = two independent far-field extractions
  (Kochin integral and free-surface probe).
* Negative control: the anchor sheet's own locator expression is scored against
  the BEM result, to show the acceptance metric is not vacuous.
* Acceptance: ``rel_error = |got - ref| / |ref| <= 0.05`` for every frequency
  (worst case over omega), as specified by the anchor.
* Stopping rule: the five frequencies are run once at the finest mesh after the
  refinement sweep; neither the tolerance nor the references are touched
  afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_CASE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CASE_DIR.parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_CASE_DIR))

import numpy as np  # noqa: E402

import reference as ref  # noqa: E402  (local, library-free references)
from tensorbem.finite_depth import finite_depth_wavenumber  # noqa: E402
from tensorbem.wavemaker import (  # noqa: E402
    exact_elevation,
    solve_wavemaker,
    transfer_function,
)

MISSION_ID = 31572
ROUND = 1
PANEL_SWEEP = (8, 16, 32, 64)
AUDIT_GATE = 1e-12


def jsonable(obj):
    """Recursively convert numpy scalars/arrays to plain JSON types."""
    import numpy as _np

    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, _np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, _np.generic):
        return jsonable(obj.item())
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    return obj


# --------------------------------------------------------------------------
# Reference audit
# --------------------------------------------------------------------------
def audit_reference(omega: float, params: dict) -> dict:
    """Four independent routes to the Biesel-Havelock piston ``H/S`` at ``omega``."""
    depth = params["depth_m"]
    g = params["g_m_s2"]
    stroke = 1.0

    # route A: library closed form (library dispersion not needed: kh given)
    k_lib = finite_depth_wavenumber(omega * omega / g, depth)
    kh_lib = k_lib * depth
    route_a = transfer_function("piston", kh_lib)

    # route B: independent closed form + independent dispersion bisection
    k_ind = ref.dispersion_k(omega, depth, g)
    route_b = ref.biesel_piston(k_ind * depth)

    # route C: library dispersion + independent closed form
    route_c = ref.biesel_piston(kh_lib)

    # route D: full eigenfunction field (evanescent modes kept), 8 wavelengths
    # downstream: |eta| is the progressive-wave amplitude, H = 2 |eta|
    wavelength = 2.0 * math.pi / k_lib
    eta_far = exact_elevation(
        "piston",
        [8.0 * wavelength],
        kh=kh_lib,
        depth=depth,
        stroke=stroke,
        modes=20,
        gravity=g,
    )[0]
    route_d = 2.0 * abs(eta_far) / stroke

    routes = {"A_library_closed_form": float(route_a),
              "B_independent_closed_form": float(route_b),
              "C_library_dispersion": float(route_c),
              "D_eigenfunction_field": float(route_d)}
    values = list(routes.values())
    spread = float(max(values) - min(values))
    return {
        "omega_rad_s": omega,
        "k_m_inv": k_lib,
        "kh": kh_lib,
        "wavelength_m": wavelength,
        "routes": routes,
        "spread": spread,
        "audit_gate": AUDIT_GATE,
        "audit_passed": bool(spread <= AUDIT_GATE),
    }


# --------------------------------------------------------------------------
# Main case
# --------------------------------------------------------------------------
def run_case(params: dict, *, with_figures: bool = True, figures_dir: Path | None = None) -> dict:
    depth = params["depth_m"]
    g = params["g_m_s2"]
    omegas = list(params["omega_values"])
    stroke = 1.0

    audits = {f"omega_{o:g}": audit_reference(o, params) for o in omegas}
    audit_ok = all(a["audit_passed"] for a in audits.values())

    # --- BEM sweep -------------------------------------------------------
    bem: dict[str, dict] = {}
    for omega in omegas:
        key = f"omega_{omega:g}"
        kh = audits[key]["kh"]
        meshes = {}
        for panels in PANEL_SWEEP:
            t0 = time.perf_counter()
            res = solve_wavemaker(
                "piston",
                kh=kh,
                depth=depth,
                panels=panels,
                stroke=stroke,
                gravity=g,
            )
            meshes[str(panels)] = {
                "H_over_S": res.transfer_bem,
                "relative_error_vs_closed_form": res.relative_error,
                "route_disagreement": res.route_disagreement,
                "condition_number": res.condition_number,
                "relative_residual": res.relative_residual,
                "kochin_abs": abs(res.kochan_amplitude),
                "probe_abs": abs(res.probe_amplitude),
                "seconds": time.perf_counter() - t0,
            }
        bem[key] = {"kh": kh, "omega": res.omega, "meshes": meshes}

    # --- scoring ---------------------------------------------------------
    ref_values, got_values, rel_errors = {}, {}, {}
    for omega in omegas:
        key = f"omega_{omega:g}"
        ref_v = audits[key]["routes"]["A_library_closed_form"]
        got_v = bem[key]["meshes"][str(max(PANEL_SWEEP))]["H_over_S"]
        ref_values[key] = ref_v
        got_values[key] = got_v
        rel_errors[key] = abs(got_v - ref_v) / abs(ref_v)
    worst_key = max(rel_errors, key=lambda k: rel_errors[k])
    worst = rel_errors[worst_key]
    rel_tol = params["tolerance"]["rel_tol"]

    # --- secondary studies ------------------------------------------------
    # (a) wall-motion sensitivity: the same machinery on a bed-hinged flap
    flap = {}
    for omega in omegas:
        key = f"omega_{omega:g}"
        kh = audits[key]["kh"]
        res = solve_wavemaker("flap", kh=kh, depth=depth, panels=64, stroke=stroke, gravity=g)
        closed = ref.biesel_flap(kh)
        flap[key] = {
            "H_over_S_bem": res.transfer_bem,
            "H_over_S_closed_form": closed,
            "relative_error": abs(res.transfer_bem - closed) / closed,
        }

    # (b) anchor-sheet reference audit: where the handed-over numbers come from
    design_refs = params.get("original_ref", [])
    design_audit = []
    for entry in design_refs:
        omega = entry["omega_rad_s"]
        design_value = entry["value"]
        reproduced_dw = ref.designer_formula(
            omega, depth, g=g, wavenumber="deep_water"
        )
        corrected_fd = ref.designer_formula(
            omega, depth, g=g, wavenumber="finite_depth"
        )
        design_audit.append({
            "omega_rad_s": omega,
            "anchor_value": design_value,
            "anchor_formula_deep_water_dispersion": reproduced_dw,
            "anchor_formula_finite_depth_dispersion": corrected_fd,
            "reproduction_rel_error_vs_anchor": abs(reproduced_dw - design_value) / abs(design_value),
            "audited_biesel_havelock": ref_values[f"omega_{omega:g}"],
            "bem_value": got_values[f"omega_{omega:g}"],
            "bem_rel_error_vs_anchor_value": abs(got_values[f"omega_{omega:g}"] - design_value) / abs(design_value),
            "bem_rel_error_vs_anchor_formula_corrected": abs(got_values[f"omega_{omega:g}"] - corrected_fd) / abs(corrected_fd),
        })

    # (c) negative control: the acceptance metric must be able to fail
    negative_control = {
        "quantity": "BEM H/S vs anchor-sheet locator expression (finite-depth dispersion)",
        "rel_error": {
            f"omega_{omega:g}": abs(
                got_values[f"omega_{omega:g}"]
                - ref.designer_formula(omega, depth, g=g, wavenumber="finite_depth")
            ) / abs(ref.designer_formula(omega, depth, g=g, wavenumber="finite_depth"))
            for omega in omegas
        },
    }
    negative_control["worst_rel_error"] = max(negative_control["rel_error"].values())

    # (d) transverse-mode context for the 10 m wide flume of the anchor sheet
    omega_first_transverse = ref.transverse_first_mode_omega(
        params["flume_width_m"], depth, g
    )

    passed = bool(audit_ok and worst <= rel_tol)

    results = {
        "case": "BEM-WAVE-FLUME-TRANSFER",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": params,
        "reference_audit": audits,
        "reference_audit_passed": audit_ok,
        "bem": bem,
        "ref": ref_values,
        "got": got_values,
        "rel_error": rel_errors,
        "worst_rel_error": worst,
        "worst_omega_key": worst_key,
        "tolerance": {"rel_tol": rel_tol},
        "verdict_passed": passed,
        "secondary_studies": {
            "flap_wall_motion": flap,
            "anchor_sheet_reference_audit": design_audit,
            "negative_control": negative_control,
            "long_wave_limit_rel_error": ref.long_wave_limit_error(),
            "deep_water_limit_rel_error": ref.deep_water_limit_error(),
            "first_transverse_mode_omega_rad_s": omega_first_transverse,
            "flume_width_m": params["flume_width_m"],
        },
    }

    if with_figures:
        results["figures"] = make_figures(results, figures_dir or (_REPO_ROOT / "docs" / f"m{MISSION_ID}"))

    return results


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def make_figures(results: dict, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    params = results["params"]
    omegas = list(params["omega_values"])
    keys = [f"omega_{o:g}" for o in omegas]
    written = []

    # fig 1: transfer function vs omega (BEM vs closed form vs anchor sheet)
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=140)
    ax.plot(omegas, [results["ref"][k] for k in keys], "o-", color="#1f4e79",
            label="Biesel-Havelock closed form (audited)")
    ax.plot(omegas, [results["got"][k] for k in keys], "s", mfc="none", ms=9,
            color="#c00000", label="TensorBEM BEM (64 panels)")
    for entry in results["secondary_studies"]["anchor_sheet_reference_audit"]:
        ax.plot(entry["omega_rad_s"], entry["anchor_value"], "^", color="#7f7f7f",
                label="anchor-sheet value (audited: deep-water dispersion)")
        ax.plot(entry["omega_rad_s"], entry["anchor_formula_finite_depth_dispersion"],
                "x", color="#2e7d32", ms=8,
                label="anchor-sheet formula, finite-depth dispersion")
    ax.set_xlabel(r"$\omega$  [rad/s]")
    ax.set_ylabel(r"$H/S$  [-]")
    ax.set_title("Piston wavemaker transfer function, constant-depth flume (h = 1 m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    p = out_dir / "fig1_transfer_function.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p.relative_to(_REPO_ROOT)))

    # fig 2: free-surface elevation field (near wall) and the wave profile
    key = keys[2] if len(keys) > 2 else keys[0]
    kh = results["bem"][key]["kh"]
    depth = params["depth_m"]
    g = params["g_m_s2"]
    wavelength = 2.0 * math.pi / (kh / depth)
    x = np.linspace(0.0, 6.0 * wavelength, 1200)
    eta = exact_elevation("piston", x, kh=kh, depth=depth, stroke=1.0, modes=20, gravity=g)
    env = np.abs(eta)

    # progressive-wave amplitude of the closed-form solution (far downstream)
    eta_far = exact_elevation("piston", [8.0 * wavelength], kh=kh, depth=depth,
                               stroke=1.0, modes=20, gravity=g)[0]
    eta_a = eta_far * np.exp(-1j * kh * 8.0)
    progressive = eta_a * np.exp(1j * kh * x)

    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=140)
    ribbon = np.vstack([np.real(eta), np.real(eta)])
    cf = ax.pcolormesh(x / wavelength, np.array([0.0, 1.0]), ribbon,
                        cmap="RdBu_r", shading="auto")
    ax.plot(x / wavelength, np.real(eta), color="k", lw=1.0, label="exact field  Re $\\eta$")
    ax.plot(x / wavelength, env, color="0.35", ls="--", lw=0.9, label="envelope $|\\eta|$")
    ax.plot(x / wavelength, np.real(progressive), color="#c00000", ls=":", lw=1.2,
            label="closed-form progressive wave")
    ax.set_xlabel(r"$x/\lambda$  [-]")
    ax.set_ylabel("normalised elevation")
    ax.set_yticks([])
    ax.set_title(
        r"Free-surface elevation $\eta(x)$ at $\omega=%.0f$ rad/s (kh = %.3f): "
        "evanescent modes near the wall" % (omegas[2] if len(omegas) > 2 else omegas[0], kh)
    )
    fig.colorbar(cf, ax=ax, label=r"$\eta$  [m per m stroke]")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    p = out_dir / "fig2_surface_elevation.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p.relative_to(_REPO_ROOT)))

    # fig 3: mesh convergence of the transfer function
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=140)
    for omega, key in zip(omegas, keys):
        errs = [
            results["bem"][key]["meshes"][str(p_)]["relative_error_vs_closed_form"]
            for p_ in PANEL_SWEEP
        ]
        ax.semilogy(PANEL_SWEEP, np.maximum(errs, 1e-18), "o-", label=rf"$\omega$={omega:g}")
    ax.set_xlabel("panels")
    ax.set_ylabel("relative error vs closed form")
    ax.set_title("Mesh convergence of the wavemaker transfer function")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = out_dir / "fig3_mesh_convergence.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(str(p.relative_to(_REPO_ROOT)))
    return written


# --------------------------------------------------------------------------
# Case file / verdict
# --------------------------------------------------------------------------
def build_case_params() -> dict:
    """The anchor parameters plus the audited reference values."""
    params = {
        "g_m_s2": 9.80665,
        "depth_m": 1.0,
        "rho_kg_m3": 1025.0,
        "omega_values": [1.0, 2.0, 3.0, 4.0, 5.0],
        "flume_width_m": 10.0,
        "piston_submergence_ratio": 0.5,
        "kind": "piston",
        "stroke_m": 1.0,
        "dispersion": "omega^2 = g k tanh(k h) (finite depth)",
        "tolerance": {
            "rel_tol": 0.05,
            "quantity": "Transfer function H(omega) vs Biesel-Havelock closed form, worst case over all omega",
        },
    }
    return params


def build_case_json(params: dict, audits: dict) -> dict:
    ref_entries = []
    for omega in params["omega_values"]:
        key = f"omega_{omega:g}"
        ref_entries.append({
            "unit": "dimensionless (H/S)",
            "value": audits[key]["routes"]["A_library_closed_form"],
            "source": (
                "Biesel, F. & Suquet, F. (1951), La Houille Blanche 6, 147; "
                "Havelock, T.H. (1929), Phil. Mag. 8, 569; Dean & Dalrymple (1991), ch. 6; "
                "closed form H/S = 4 sinh^2(kh)/(2kh + sinh 2kh) with omega^2 = g k tanh(kh)"
            ),
            "locator": "benchmarks/BEM-WAVE-FLUME-TRANSFER/results.json reference_audit",
            "quantity": f"Transfer function H/S at omega = {omega:g} rad/s",
        })
    return {
        "code": "BEM-WAVE-FLUME-TRANSFER",
        "title": "Linear wavemaker transfer functions in a constant-depth flume: Biesel-Havelock closed form",
        "physics": (
            "Vertical piston-type wavemaker in a constant-depth flume (depth h = 1 m). "
            "The transfer function H/S (progressive-wave height per unit stroke) is "
            "compared against the Biesel (1951) / Havelock (1929) closed form for "
            "finite-depth wave generation, over omega = 1..5 rad/s."
        ),
        "params": params,
        "ref": ref_entries,
        "tolerance": params["tolerance"],
        "suggested_command": "python3 benchmarks/BEM-WAVE-FLUME-TRANSFER/run.py",
        "compute_estimate": "~1 min CPU (5 frequencies x 4 meshes, 2-D finite-depth BEM)",
        "supersedes": {
            "note": (
                "The anchor design sheet's three reference numbers are not the "
                "Biesel-Havelock transfer function; they are reproduced to <= 0.4 % by "
                "its own locator expression evaluated with the deep-water wavenumber "
                "k = omega^2/g (the finite-depth tanh(kh) factor dropped). The audited "
                "values above supersede them; see results.json "
                "secondary_studies.anchor_sheet_reference_audit."
            ),
            "original_ref": [
                {"omega_rad_s": 1.0, "value": 0.001844},
                {"omega_rad_s": 3.0, "value": 0.064896},
                {"omega_rad_s": 5.0, "value": 0.030125},
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-case", action="store_true",
                        help="(re)generate case.json from a fresh reference audit")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--figures-dir", default=None)
    args = parser.parse_args()

    params = build_case_params()
    case_path = _CASE_DIR / "case.json"

    if args.emit_case:
        audits = {f"omega_{o:g}": audit_reference(o, params) for o in params["omega_values"]}
        case = build_case_json(params, audits)
        case_path.write_text(json.dumps(case, indent=2) + "\n")
        print(f"wrote {case_path}")

    case = json.loads(case_path.read_text())
    params = dict(case["params"])
    # the anchor sheet's original (audited) numbers travel with the case file
    params["original_ref"] = case.get("supersedes", {}).get("original_ref", [])
    # zero-hand-copy guard: the audited reference must equal the values pinned
    # in case.json (otherwise the case file is stale or hand-edited).
    audits = {f"omega_{o:g}": audit_reference(o, params) for o in params["omega_values"]}
    pinned = {f"omega_{e['quantity'].split('= ')[1].split(' rad')[0]}": e["value"]
              for e in case["ref"]}
    for key, audit in audits.items():
        audited = audit["routes"]["A_library_closed_form"]
        if abs(pinned[key] - audited) > 1e-12:
            raise SystemExit(
                f"case.json reference for {key} ({pinned[key]!r}) disagrees with the "
                f"fresh audit ({audited!r}); re-run with --emit-case"
            )

    figures_dir = Path(args.figures_dir) if args.figures_dir else None
    results = run_case(params, with_figures=not args.no_figures, figures_dir=figures_dir)

    results = jsonable(results)
    results_path = _CASE_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n")

    rel_tol = results["tolerance"]["rel_tol"]
    worst = results["worst_rel_error"]
    passed = results["verdict_passed"]
    design_audit = results["secondary_studies"]["anchor_sheet_reference_audit"]
    original_to_audited = "; ".join(
        f"omega={e['omega_rad_s']:g}: {e['anchor_value']:.6g} -> {e['audited_biesel_havelock']:.6g}"
        for e in design_audit
    )

    audit_spread = max(a["spread"] for a in results["reference_audit"].values())
    max_repro = max(e["reproduction_rel_error_vs_anchor"] for e in design_audit)
    max_anchor_gap = max(e["bem_rel_error_vs_anchor_value"] for e in design_audit)
    neg_factor = results["secondary_studies"]["negative_control"]["worst_rel_error"]
    transverse_omega = results["secondary_studies"]["first_transverse_mode_omega_rad_s"]
    notes = (
        "Reference audit before scoring (predeclared, 4 independent routes, spread "
        + f"{audit_spread:.3e} <= {AUDIT_GATE:g}): "
        "(A) tensorbem.wavemaker.transfer_function closed form; "
        "(B) independent closed form with an independent dispersion bisection (omega^2 = g k tanh(kh)); "
        "(C) library dispersion finite_depth_wavenumber with the independent closed form; "
        "(D) full eigenfunction field with 20 evanescent modes evaluated 8 wavelengths downstream "
        "(H/S = 2|eta|/S). "
        "REFERENCE CORRECTION (anchor design sheet): the three handed-over numbers are NOT the "
        "Biesel-Havelock transfer function - they sit 10x to 180x below it. They are reproduced to "
        + f"{max_repro:.1e} relative by the anchor's own locator expression "
        "2 sinh(kh)/[kh sinh(2kh) + 2kh + sinh(2kh)] * (1 - cosh(k h_p)/cosh(kh)) evaluated with the "
        "DEEP-WATER wavenumber k = omega^2/g, i.e. the finite-depth tanh(kh) factor of the dispersion "
        "relation was dropped; that expression is itself not a classical wavemaker result (the classical "
        "denominator is 2kh + sinh 2kh). Per the mission instruction the audited literature values "
        "supersede them: " + original_to_audited + ". "
        "Scored against the audited values, the TensorBEM BEM solve reproduces the closed form with worst "
        + f"relative error {worst:.3e} over omega = 1..5 rad/s (tolerance {rel_tol:g}). Under the "
        "as-designed (defective) numbers the same run would read FAIL by construction (relative error up "
        + f"to {max_anchor_gap:.3g}) - see results.json "
        "secondary_studies.anchor_sheet_reference_audit (bem_rel_error_vs_anchor_value). "
        "Scope/limits: 1-D (per-unit-width) theory, so transverse modes of the 10 m wide flume (first "
        + f"transverse mode at omega = {transverse_omega:.3f} rad/s) are ignored; the anchor's "
        "piston_submergence_ratio = 0.5 is not a parameter of the classical full-depth piston theory "
        "(the piston wets the whole depth) and is kept only as design context. Negative control: the BEM "
        "result differs from the anchor-sheet expression (finite-depth dispersion) by a factor of "
        + f"{neg_factor:.3g}, so the acceptance metric is not vacuous."
    )

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            **{key: value for key, value in results["ref"].items()},
            "source": (
                "Biesel (1951) / Havelock (1929) closed form H/S = 4 sinh^2(kh)/(2kh + sinh 2kh), "
                "finite-depth dispersion omega^2 = g k tanh(kh); audited by four independent routes"
            ),
            "audit_spread_max": max(a["spread"] for a in results["reference_audit"].values()),
            "audit_routes": results["reference_audit"],
        },
        "got": {
            **{key: value for key, value in results["got"].items()},
            "source": (
                "TensorBEM finite-depth BEM wavemaker solve (tensorbem.wavemaker.solve_wavemaker, "
                f"Kochin far-field route, {max(PANEL_SWEEP)} panels, unit stroke)"
            ),
            "mesh_sweep": results["bem"],
        },
        "rel_error": {
            **{key: value for key, value in results["rel_error"].items()},
            "worst": worst,
            "worst_omega": results["worst_omega_key"],
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "Transfer function H(omega) vs Biesel-Havelock closed form, worst case over all omega",
            "passed": passed,
        },
        "repro_cmd": "python3 benchmarks/BEM-WAVE-FLUME-TRANSFER/run.py",
        "artifacts": [
            "benchmarks/BEM-WAVE-FLUME-TRANSFER/case.json",
            "benchmarks/BEM-WAVE-FLUME-TRANSFER/reference.py",
            "benchmarks/BEM-WAVE-FLUME-TRANSFER/run.py",
            "benchmarks/BEM-WAVE-FLUME-TRANSFER/results.json",
            "benchmarks/BEM-WAVE-FLUME-TRANSFER/verdict.json",
            "tests/test_bem_wave_flume_transfer.py",
            "docs/m31572/fig1_transfer_function.png",
            "docs/m31572/fig2_surface_elevation.png",
            "docs/m31572/fig3_mesh_convergence.png",
            "docs/m31572/REPORT.md",
        ],
        "notes": notes,
    }
    if not passed:
        verdict["fail_stage"] = "comparison"
        verdict["failure_reason"] = (
            f"worst relative error {worst:.3e} exceeds the anchor tolerance {rel_tol:g}"
            if worst > rel_tol
            else "reference audit routes disagree beyond the internal gate"
        )

    verdict_path = _CASE_DIR / "verdict.json"
    verdict_path.write_text(json.dumps(jsonable(verdict), indent=2) + "\n")

    print(json.dumps({
        "verdict": verdict["verdict"],
        "worst_rel_error": worst,
        "tolerance": rel_tol,
        "ref": results["ref"],
        "got": results["got"],
        "results": str(results_path),
        "verdict_file": str(verdict_path),
    }, indent=2))


if __name__ == "__main__":
    main()
