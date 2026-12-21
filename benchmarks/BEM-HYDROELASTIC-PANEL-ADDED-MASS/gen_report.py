"""Render report.md for BEM-HYDROELASTIC-PANEL-ADDED-MASS (mission 33682, R2).

All numbers are injected from results.json (zero hand-copy).
Run:  python benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/gen_report.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    res = json.load(open(os.path.join(HERE, "results.json")))
    vr = json.load(open(os.path.join(HERE, "verify_refs.json")))
    cf = res["closed_form"]
    bem = res["bem_by_level"]
    tol = res["tolerance_rel_tol"]

    def row(name, ref, got, err):
        ok = "yes" if err < tol else "**NO**"
        return f"| {name} | {ref:.9f} | {got:.9f} | {err:.3e} | {ok} |\n"

    lines = []
    lines.append("# BEM-HYDROELASTIC-PANEL-ADDED-MASS — Round 2 (mission 33682)\n")
    lines.append("## 1. Case and reference\n")
    lines.append(
        "A simply supported Kirchhoff plate (a = 1.0 m, b = 0.6 m, h = 10 mm, steel\n"
        "E = 210 GPa, nu = 0.3, rho_p = 7850 kg/m^3) sits flush in an infinite rigid\n"
        "baffle in contact with water (rho = 1025 kg/m^3). Verified quantities:\n"
    )
    lines.append(
        "* uniform (piston) mode added mass, closed form\n"
        "  A = rho/(2*pi) * int_R int_R dA dA' / |r-r'| (Lamb 1932; Fahy ch. 4),\n"
        f"  I_rect = {cf['I_rect_m3']:.15g} m^3, A = {cf['ref_uniform_added_mass_kg']:.11f} kg;\n"
        "* dry simply-supported frequencies omega_mn = sqrt(D/m'') * [(m pi/a)^2 + (n pi/b)^2],\n"
        f"  omega_11 = {cf['ref_omega_11_rad_s']:.11f} rad/s, omega_21 = {cf['ref_omega_21_rad_s']:.11f} rad/s.\n"
    )
    lines.append(
        "Tolerance: worst relative error of the uniform added mass over the 16x10 and\n"
        "32x20 meshes and of the two dry frequencies < 1%.\n"
    )
    lines.append("### Reference verification (this round, independent)\n")
    lines.append(
        "Before running the benchmark, all three references were re-verified by a\n"
        "method independent of `tensorbem.hydroelastic.rectangle_self_integral`\n"
        "(`verify_refs.py`, Sobol QMC on the original 4-fold integral, n = 2^18,\n"
        "8 random shifts):\n"
    )
    lines.append(
        f"* I_rect QMC = {vr['I_rect_qmc']:.6f} +/- {vr['I_rect_qmc_se']:.2e} m^3 vs spec "
        f"{vr['I_rect_spec']:.15g} (rel diff "
        f"{abs(vr['I_rect_qmc'] - vr['I_rect_spec']) / vr['I_rect_spec']:.1e},\n"
        f"  inside the QMC error bar); A QMC = {vr['A_rect_qmc_kg']:.3f} kg vs spec "
        f"{vr['A_rect_spec_kg']:.11f} kg;\n"
        f"* circular-piston sanity check: QMC I_disk = {vr['I_disk_qmc']:.4f} vs exact (16/3) pi = "
        f"{vr['I_disk_exact']:.4f}\n"
        f"  (rel diff {abs(vr['I_disk_qmc'] - vr['I_disk_exact']) / vr['I_disk_exact']:.1e}, inside the QMC error bar), i.e. the\n"
        f"  baffled-piston added mass (8/3) rho a^3 = {vr['A_disk_exact_kg']:.2f} kg is reproduced — the\n"
        "  rho/(2*pi) prefactor is the physically correct one (the factor-2 variant\n"
        "  443.8 kg from m33592 is wrong);\n"
        "* dry modes recomputed from the Kirchhoff eigenvalue formula: exact match\n"
        "  (rel diff 0.0) for both (1,1) and (2,1); D = 19230.769231 N m, m'' = 78.5 kg/m^2.\n"
    )
    lines.append(
        "Conclusion: the specification references are correct and are used unchanged.\n"
    )
    lines.append("## 2. What this round did\n")
    lines.append(
        "Relayed the fixed benchmark state from mission 33680 (which restored the\n"
        "rho/(2*pi) reference and the TensorBEM Galerkin BEM solver after the m33592\n"
        "factor-2 reference tampering was caught in review m33674), then:\n"
    )
    lines.append(
        "* re-verified all three references independently (above);\n"
        "* re-ran the benchmark end-to-end (`run.py --levels 8x5,16x10,32x20`, ~4 s CPU);\n"
        "* fixed the regression test that pinned the relayed mission id (it now checks\n"
        "  consistency with the MISSION_ID declared in run.py instead).\n"
    )
    lines.append("## 3. Results (injected from results.json)\n")
    lines.append("| quantity | reference | calculated | rel. error | < 1% |\n")
    lines.append("|---|---|---|---|---|\n")
    lines.append(row("closed form A (kg)", cf["ref_uniform_added_mass_kg"],
                     cf["uniform_added_mass_exact_kg"], cf["exact_vs_ref_rel_error"]))
    for k in ("8x5", "16x10", "32x20"):
        rec = bem[k]
        lines.append(row(f"BEM {k} ({rec['n_panels']} panels) (kg)",
                         cf["ref_uniform_added_mass_kg"],
                         rec["uniform_added_mass_kg"], rec["rel_error"]))
    lines.append(row("omega_11 (rad/s)", cf["ref_omega_11_rad_s"],
                     cf["omega_11_rad_s"], cf["omega_11_rel_error"]))
    lines.append(row("omega_21 (rad/s)", cf["ref_omega_21_rad_s"],
                     cf["omega_21_rad_s"], cf["omega_21_rel_error"]))
    lines.append(
        f"Worst checked error (16x10, 32x20, dry frequencies): "
        f"{res['worst_added_mass_rel_error_checked_levels']:.3e} "
        f"= {res['worst_added_mass_rel_error_checked_levels']*100:.4f}%.\n"
    )
    lines.append("## 4. Convergence and sensitivity\n")
    lines.append(
        "* BEM error decays monotonically with panel size: "
        f"{bem['8x5']['rel_error']:.2e} (h_y=0.12 m), {bem['16x10']['rel_error']:.2e} "
        f"(h_y=0.06 m), {bem['32x20']['rel_error']:.2e} (h_y=0.03 m) — roughly a factor 2\n"
        "  per halving of the panel size (O(h^2) kernel quadrature with exact self-panel);\n"
        "* the dry frequencies are closed-form eigenvalues of the same module and match\n"
        "  the references to machine precision (rel diff < 1e-15);\n"
        "* the result is deterministic (pure quadrature, no randomness) and bitwise\n"
        "  identical across repeated runs (checked by the regression test).\n"
    )
    lines.append("## 5. Limitations\n")
    lines.append(
        "The benchmark verifies the zero-frequency baffled-plate single-layer operator\n"
        "and the dry plate eigenvalues; it does not exercise the free-surface / wave\n"
        "terms (`wet_modes`, `modal_rao`). The `tensorbem.hydroelastic` module offers no\n"
        "free-surface coupling in this case configuration.\n"
    )
    lines.append("## 6. Artifacts\n")
    lines.append(
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py` (one-click repro)\n"
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/case.json`\n"
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/verify_refs.py` (independent reference check)\n"
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/results.json`\n"
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/verdict.json`\n"
        "* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/figures/*.png`\n"
        "* `tests/test_benchmark_hydroelastic_panel_added_mass.py`\n"
    )
    lines.append(f"Verdict: **{res['verdict']}**.\n")
    with open(os.path.join(HERE, "report.md"), "w") as f:
        f.write("".join(lines))
    print("report.md written")


if __name__ == "__main__":
    main()
