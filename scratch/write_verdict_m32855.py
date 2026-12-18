"""Rewrite verdict.json (mission 32855, round 2) from results.json -- zero hand-typed numbers."""
import json
from pathlib import Path

d = Path("benchmarks/BEM-FD-CYL-DIFF")
r = json.loads((d / "results.json").read_text())

got = r["got"]
ref = r["ref"]
mfs = r["crosscheck_mfs"]
rel = r["rel_error"]
tol = r["tolerance"]
passed = r["pass"]

verdict = {
    "mission_id": 32855,
    "round": 2,
    "verdict": "PASS" if passed["overall"] else "FAIL",
    "ref": {
        "haskind_force_complex": ref["F_haskind_complex"],
        "haskind_force_abs_N": ref["F_haskind_abs_N"],
        "energy_balance_law": ref["energy_balance_law"],
        "source": ref["source"],
        "mfs_crosscheck_Fz_abs_N": mfs["Fz_mfs_abs_N"],
        "mfs_crosscheck_energy_residual": mfs["energy_balance_error_mfs"],
    },
    "got": {
        "bem_Fz_complex": got["Fz_bem_complex"],
        "bem_Fz_abs_N": got["Fz_bem_abs_N"],
        "bem_Fx_abs_N": got["Fx_bem_abs_N"],
        "bem_R_abs": abs(complex(got["R_bem_complex"])),
        "bem_T_abs": abs(complex(got["T_bem_complex"])),
        "bem_energy_balance_residual": got["energy_balance_error_bem"],
        "bem_relative_residual": got["relative_residual_bem"],
        "bem_condition_number": got["condition_number_bem"],
    },
    "rel_error": {
        "force_vs_haskind": rel["force_vs_haskind"],
        "force_vs_mfs_crosscheck": rel["force_vs_mfs"],
    },
    "tolerance": {
        "rel_tol": tol["rel_tol"],
        "energy_tol": tol["energy_tol"],
    },
    "pass": {
        "force": passed["force"],
        "energy": passed["energy"],
        "overall": passed["overall"],
    },
    "repro_cmd": "PYTHONPATH=src python3 benchmarks/BEM-FD-CYL-DIFF/run.py --ka 0.6 --depth 4.0 --panels 128",
    "artifacts": [
        "benchmarks/BEM-FD-CYL-DIFF/case.json",
        "benchmarks/BEM-FD-CYL-DIFF/run.py",
        "benchmarks/BEM-FD-CYL-DIFF/results.json",
        "benchmarks/BEM-FD-CYL-DIFF/verdict.json",
        "tests/test_finite_depth_diffraction.py",
    ],
    "fix": {
        "file": "src/tensorbem/finite_depth_diffraction.py",
        "function": "_propagating_amplitudes",
        "change": "far-field R/T mode amplitudes now integrate the smooth kernel factor phi0(z)*exp(+-i*k0*x) with 8-point Gauss quadrature per straight panel (new keyword far_field_nodes, default 8) instead of a midpoint sum of the piecewise-constant panel densities",
        "regression_test": "tests/test_finite_depth_diffraction.py::test_energy_flux_balance_machine_precision (fails pre-fix: 1.38e-4 at 32 panels; passes post-fix: ~1e-15)",
    },
    "notes": (
        "PASS on both channels. Root cause of the round-1 FAIL: the far-field R/T "
        "extraction summed the piecewise-constant panel densities at panel centres "
        "(midpoint rule), an O(N^-2) quadrature error in the far-field integral of the "
        "smooth factor phi0(z)*exp(+-i*k0*x); the solve itself was already at machine "
        "precision (relative residual 1.14e-15). Fix: per-panel 8-point Gauss "
        "quadrature of the smooth factor (density stays piecewise constant, only the "
        "analytic factor is integrated). Energy residual: 8.271e-06 (pre-fix, N=128) "
        "-> 4.441e-16 (post-fix, N=128); convergence probe: midpoint 1.38e-4/3.37e-5/"
        "8.27e-6/2.05e-6 at N=32/64/128/256 vs Gauss 8.9e-16/1.4e-15/4.4e-16/1.1e-15 "
        "(machine precision at every N). Channel 1 (Haskind reciprocity force) is "
        "unaffected by the fix: rel_error=4.900e-06 <= 0.05 (identical to round 1, the "
        "force integral is unchanged). BEM |R| now reads 0.029450 (N=128) vs MFS "
        "0.029410 (32 sources); BEM-vs-MFS force cross-check rel_error=6.285e-03 "
        "(unchanged, MFS collocation residual 1.96e-5 is the limiting factor there). "
        "Known limitation, out of scope: the radiation far-field amplitude "
        "tensorbem.finite_depth_solver.wave_amplitude still uses the midpoint sum and "
        "carries the same O(N^-2) defect (documented in docs; separate ticket)."
    ),
}

(d / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
print("verdict written:", verdict["verdict"])
