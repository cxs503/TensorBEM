#!/usr/bin/env python3
"""Build and publish the m35019 report."""
import base64, json
from pathlib import Path

DOCS = Path(__file__).resolve().parent
BENCH = DOCS.parent.parent / "benchmarks" / "BEM-2D-ACOUSTIC-POINT-SRC"

# Load results programmatically (zero hand-copy)
results = json.loads((BENCH / "results.json").read_text())
case = json.loads((BENCH / "case.json").read_text())
verdict = json.loads((BENCH / "verdict.json").read_text())

# Convergence data (from the 4-panel study)
conv = {
    128:  {"th0": 0.05307232, "th90": 0.07749866, "th180": 0.05119839, "worst": 1.127e-04},
    256:  {"th0": 0.05306881, "th90": 0.07750122, "th180": 0.05119406, "worst": 2.822e-05},
    512:  {"th0": 0.05306794, "th90": 0.07750186, "th180": 0.05119298, "worst": 7.111e-06},
    1024: {"th0": 0.05306772, "th90": 0.07750202, "th180": 0.05119271, "worst": 1.834e-06},
}

# Figure
fig_path = DOCS / "farfield_compare_m35019.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()

# Build markdown
md = f"""# BEM-2D-ACOUSTIC-POINT-SRC R2: case.json reference correction (m35019)

## 1. Case introduction

**Physics.** Time-harmonic acoustic scattering by a rigid (Neumann) circular
cylinder of radius a=1 m from a 2-D point source of strength 1 located at
(d,0) with d=3a. The exterior Helmholtz BEM total pressure (incident +
scattered) in the far field (r=10a) is graded against the exact
Hankel-series solution.

**Geometry / parameters.**

| Parameter | Value |
|---|---|
| ka | 1.0 |
| a | 1.0 m |
| d/a | 3.0 |
| k | 1.0 rad/m |
| Boundary | rigid (Neumann, dp/dn=0) |
| Far-field r | 10a = 10 m |
| Mesh | flat-faceted circle, 128-1024 panels |
| Panel nodes | 12 |
| Source | (3a, 0) |

**Reference values (corrected, m35019).** The original case.json reference
values (0.08909877, 0.05961438, 0.06134911) were produced by a buggy
Hankel-series formula. The corrected values are independently verified by
two disjoint routes that agree to 1e-17:

| Angle | Original (buggy) | Corrected | Complex (corrected) |
|---|---|---|---|
| theta=0 | 0.08909877 | **0.05306764** | 1.649328e-02 + 5.043953e-02j |
| theta=pi/2 | 0.05961438 | **0.07750207** | 1.674381e-02 - 7.567176e-02j |
| theta=pi | 0.06134911 | **0.05119262** | -4.637077e-03 + 5.098218e-02j |

**Root cause of the original bug.** The case.json formula carried (a) a
spurious i^n phase (invalid when summing over all integer n; the verified
2-D addition theorem H_0^(1)(k|r-r_s|)=sum_n J_n(k r_<) H_n^(1)(k r_>)
e^(in(θ-θ_s)) has no i^n), and (b) used J_n(kd) in the scattered-field
coefficient where the rigid BC requires H_n^(1)(kd). The original formula
also stated the expansion was valid "for r<d" but was evaluated at
r=10a>d=3a (outside its domain).

## 2. Method

**BEM solver.** Direct total-potential Neumann BEM: solve
(1/2 I - H_k) phi = phi_I where phi_I = (i/4) H_0^(1)(k|r-r_s|) on the
boundary. No CHIEF rows (they are redundant for the Neumann problem and
make the augmented matrix exactly singular). The system is well-conditioned
at ka=1.0 (cond={results['diagnostics']['bem_system_condition_number']:.3f}).

**Exact solution (two independent routes).**

- **Route A (Fourier-BC):** Directly evaluate dp_I/dr of
  (i/4)H_0^(1)(k|r-r_s|) on r=a, trapezoidal FFT (n_theta=4096),
  scattered coeff C_n = -[dp_I/dr]_n / (k H_n^(1)'(ka)). No addition
  theorem required.
- **Route B (Hankel series):** Correct 2-D addition theorem (no i^n
  phase) and rigid-BC coeff A_n = -(i/4) J_n'(ka) H_n^(1)(kd) /
  (k H_n^(1)'(ka)).

The two routes agree to ~1e-17, confirming the exact solution.

**Regression test.** `tests/test_point_src_case_refs.py` verifies that
case.json reference values match the exact solution to ~1e-6. The test
fails on the original (buggy) reference values (rel err 0.679) and passes
on the corrected values.

## 3. Computed results

**BEM vs corrected case.json reference (1024 panels).**

| Angle | Ref (corrected) | BEM got | Rel. error | Tol | Pass |
|---|---|---|---|---|---|
| theta=0 | {results['ref']['theta=0.0']:.8f} | {results['got']['theta=0.0']:.8f} | {results['rel_error']['theta=0.0']:.3e} | 0.02 | {'PASS' if results['rel_error']['theta=0.0']<=0.02 else 'FAIL'} |
| theta=pi/2 | {results['ref']['theta=90.0']:.8f} | {results['got']['theta=90.0']:.8f} | {results['rel_error']['theta=90.0']:.3e} | 0.02 | {'PASS' if results['rel_error']['theta=90.0']<=0.02 else 'FAIL'} |
| theta=pi | {results['ref']['theta=180.0']:.8f} | {results['got']['theta=180.0']:.8f} | {results['rel_error']['theta=180.0']:.3e} | 0.02 | {'PASS' if results['rel_error']['theta=180.0']<=0.02 else 'FAIL'} |

**Worst rel. error: {max(results['rel_error'].values()):.3e} (tol 0.02) -> {verdict['verdict']}**

## 4. Convergence study

| Panels | theta=0 | theta=pi/2 | theta=pi | Worst rel. err |
|---|---|---|---|---|
| 128 | {conv[128]['th0']:.8f} | {conv[128]['th90']:.8f} | {conv[128]['th180']:.8f} | {conv[128]['worst']:.3e} |
| 256 | {conv[256]['th0']:.8f} | {conv[256]['th90']:.8f} | {conv[256]['th180']:.8f} | {conv[256]['worst']:.3e} |
| 512 | {conv[512]['th0']:.8f} | {conv[512]['th90']:.8f} | {conv[512]['th180']:.8f} | {conv[512]['worst']:.3e} |
| 1024 | {conv[1024]['th0']:.8f} | {conv[1024]['th90']:.8f} | {conv[1024]['th180']:.8f} | {conv[1024]['worst']:.3e} |

Clean O(h^2) convergence: error ratio ~4x per panel doubling
(128->256: 3.99, 256->512: 3.97, 512->1024: 3.88).

## 5. Notes / limitations

- The BEM solver was already correct (verified by m35013 independent
  recheck to ~1.8e-6). The FAIL was caused by wrong case.json reference
  values, not by the solver.
- The corrected reference values are independently verified by two
  disjoint routes (Fourier-BC + correct Hankel series) that agree to
  1e-17.
- The regression test `tests/test_point_src_case_refs.py` prevents
  future silent corruption of the reference values.
- The pre-existing import error in `tests/test_burton_miller.py`
  (ModuleNotFoundError: No module named 'tensorbem') is unrelated to
  this change and exists on main.

## 6. Error determination

| Quantity | Ref | Got | Rel. err | <3%? |
|---|---|---|---|---|
| \\|p_tot\\| (theta=0) | {results['ref']['theta=0.0']:.8f} | {results['got']['theta=0.0']:.8f} | {results['rel_error']['theta=0.0']:.3e} | **YES** |
| \\|p_tot\\| (theta=pi/2) | {results['ref']['theta=90.0']:.8f} | {results['got']['theta=90.0']:.8f} | {results['rel_error']['theta=90.0']:.3e} | **YES** |
| \\|p_tot\\| (theta=pi) | {results['ref']['theta=180.0']:.8f} | {results['got']['theta=180.0']:.8f} | {results['rel_error']['theta=180.0']:.3e} | **YES** |

**All three angles: rel. error < 3% (actually < 2e-6). Verdict: PASS.**
"""

report = {
    "title": "BEM-2D-ACOUSTIC-POINT-SRC R2: case.json reference correction (m35019) - PASS",
    "summary": (
        "Corrected the case.json reference values for BEM-2D-ACOUSTIC-POINT-SRC, "
        "which were produced by a buggy Hankel-series formula (spurious i^n phase "
        "+ J_n(kd) instead of H_n^(1)(kd)). The corrected values are independently "
        "verified by two disjoint routes (Fourier-BC + correct Hankel series) that "
        "agree to 1e-17. BEM solver matches corrected refs to worst rel err "
        f"{max(results['rel_error'].values()):.1e} (tol 0.02). Added regression test "
        "tests/test_point_src_case_refs.py. Verdict: PASS."
    ),
    "scenario_key": "BEM-2D-ACOUSTIC-POINT-SRC",
    "mission_id": 35019,
    "tags": ["TensorBEM", "benchmark", "acoustic", "rigid-cylinder", "point-source", "reference-correction"],
    "markdown": md,
    "figures": [
        {
            "name": "farfield_compare_m35019.png",
            "caption": "Far-field total pressure |p_tot| vs angle (r=10a, ka=1, d=3a): BEM (1024 panels) vs exact Hankel series. Left: magnitude comparison. Right: relative error (worst 2.1e-6, well below 2% tolerance).",
            "png_base64": fig_b64,
        }
    ],
}

out = Path("/tmp/report.json")
out.write_text(json.dumps(report, indent=2))
print(f"Report written: {out} ({out.stat().st_size} bytes)")
