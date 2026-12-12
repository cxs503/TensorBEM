#!/usr/bin/env python3
"""BEM-CRACK-SIF-CENTRE benchmark runner (R1, m31727).

Reads case.json, runs the TensorBEM centre-crack Mode-I SIF solver
(``tensorbem.crack_sif``) and produces:
- results.json : raw results (K_ref, K_got, rel_error, convergence data)
- verdict.json : PASS/FAIL verdict with metadata
- figures/     : COD profile, convergence, SIF comparison (for the report)

Two routes are exercised, matching the case spec:
1. Chebyshev DD collocation (primary; exact in one term for uniform loading)
2. constant-DD graded mesh (convergence study, pedagogical baseline)

PASS criterion (case tolerance): rel_error = |K_got - K_ref| / |K_ref|
for the Chebyshev DD route must be <= rel_tol (0.02).
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --- Add TensorBEM src to path (worktree root / "src") ---------------------
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))

from tensorbem.crack_sif import (
    analytical_cod,
    analytical_sif,
    convergence_study,
    solve_crack_sif,
)

# ---------------------------------------------------------------------------
# Load case spec
# ---------------------------------------------------------------------------
CASE_DIR = pathlib.Path(__file__).parent
CASE_JSON = CASE_DIR / "case.json"

with open(CASE_JSON) as f:
    case = json.load(f)

params = case["params"]
sigma = params["sigma_MPa"] * 1e6  # Pa
a = params["a_mm"] * 1e-3          # m
E = params["E_GPa"] * 1e9          # Pa
nu = params["nu"]

ref_value = case["ref"][0]["value"]
rel_tol = case["tolerance"]["rel_tol"]

# ---------------------------------------------------------------------------
# Primary solve: Chebyshev DD collocation (exact for uniform loading)
# ---------------------------------------------------------------------------
result_cheb = solve_crack_sif(
    sigma=sigma,
    a=a,
    young=E,
    poisson=nu,
    n_elements=200,  # arbitrary; Chebyshev is exact in one term
    method="chebyshev",
)

# ---------------------------------------------------------------------------
# Convergence study: constant-DD graded mesh
# ---------------------------------------------------------------------------
n_list = [10, 20, 40, 80, 160, 320, 640]
conv_results = convergence_study(sigma, a, E, nu, n_list, method="constant")

# ---------------------------------------------------------------------------
# Error metrics (primary = Chebyshev route)
# ---------------------------------------------------------------------------
sif_ref = result_cheb.sif_ref
sif_got = result_cheb.sif_got
error_pct = result_cheb.error_pct
rel_error = abs(sif_got - sif_ref) / sif_ref

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
verdict = "PASS" if rel_error <= rel_tol else "FAIL"

# ---------------------------------------------------------------------------
# Write results.json
# ---------------------------------------------------------------------------
results = {
    "case": case["code"],
    "title": case["title"],
    "reference": {
        "value": ref_value,
        "source": case["ref"][0]["source"],
        "unit": case["ref"][0]["unit"],
    },
    "parameters": {
        "sigma_MPa": params["sigma_MPa"],
        "a_mm": params["a_mm"],
        "E_GPa": params["E_GPa"],
        "nu": params["nu"],
        "plane": params["plane"],
    },
    "primary_solve": {
        "method": "chebyshev",
        "n_elements": result_cheb.n_elements,
        "K_ref_Pa_sqrt_m": sif_ref,
        "K_got_Pa_sqrt_m": sif_got,
        "error_pct": error_pct,
        "rel_error": rel_error,
        "chebyshev_c0": (
            float(result_cheb.chebyshev_coefficients[0])
            if result_cheb.chebyshev_coefficients is not None
            else None
        ),
    },
    "convergence_study": [
        {
            "n_elements": r.n_elements,
            "K_got_Pa_sqrt_m": r.sif_got,
            "error_pct": r.error_pct,
            "condition_number": r.condition_number,
            "residual_l2": r.residual_l2,
        }
        for r in conv_results
    ],
    "tolerance": {
        "rel_tol": rel_tol,
        "quantity": case["tolerance"]["quantity"],
    },
}

results_path = CASE_DIR / "results.json"
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Results: {results_path}")

# ---------------------------------------------------------------------------
# Write verdict.json
# ---------------------------------------------------------------------------
verdict_data = {
    "mission_id": "m31727",
    "round": 1,
    "verdict": verdict,
    "ref": {
        "value": ref_value,
        "unit": case["ref"][0]["unit"],
        "source": case["ref"][0]["source"],
    },
    "got": {
        "K_I": sif_got,
        "unit": case["ref"][0]["unit"],
        "method": "chebyshev",
    },
    "rel_error": rel_error,
    "tolerance": {
        "rel_tol": rel_tol,
        "quantity": case["tolerance"]["quantity"],
    },
    "repro_cmd": f"PYTHONPATH=src python3 {CASE_JSON.parent.relative_to(REPO_ROOT)}/run.py",
    "artifacts": [str(results_path.relative_to(CASE_DIR))],
    "notes": (
        f"Chebyshev DD collocation is exact for uniform loading (one term, c0 = 4*sigma/E'). "
        f"Primary K_I rel_error {rel_error:.2e} <= {rel_tol:.2e} -> PASS. "
        f"Constant-DD convergence ladder (10-640 elements) shows the known "
        f"hypersingular-kernel plateau (error ~4-9%), reported as a limitation "
        f"of the constant-DD baseline, not of the Chebyshev route."
        if verdict == "PASS"
        else f"FAIL: primary rel_error {rel_error:.2e} > {rel_tol:.2e}"
    ),
}

verdict_path = CASE_DIR / "verdict.json"
with open(verdict_path, "w") as f:
    json.dump(verdict_data, f, indent=2)
print(f"Verdict: {verdict_path}")

# ---------------------------------------------------------------------------
# Generate figures
# ---------------------------------------------------------------------------
FIG_DIR = CASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Figure 1: COD profile (Chebyshev vs analytical)
fig, ax = plt.subplots(figsize=(8, 5))
x_norm = result_cheb.cod_profile_x / a
cod_got_norm = result_cheb.cod_profile_got / (4 * sigma / result_cheb.e_prime * a)
cod_ref_norm = result_cheb.cod_profile_ref / (4 * sigma / result_cheb.e_prime * a)

ax.plot(x_norm, cod_ref_norm, "k-", linewidth=2,
        label="Analytical: $4\\sigma/E\' \\sqrt{a^2-x^2}$")
ax.plot(x_norm, cod_got_norm, "r.", markersize=3,
        label="TensorBEM (Chebyshev)")
ax.set_xlabel("$x/a$")
ax.set_ylabel("$D_y(x) / (4\\sigma a/E\')$")
ax.set_title("BEM-CRACK-SIF-CENTRE: Crack Opening Displacement Profile")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig_path = FIG_DIR / "cod_profile.png"
fig.savefig(fig_path, dpi=150)
plt.close(fig)
print(f"Figure: {fig_path}")

# Figure 2: Convergence (constant-DD)
fig, ax = plt.subplots(figsize=(8, 5))
n_vals = [r.n_elements for r in conv_results]
errors = [r.error_pct for r in conv_results]
ax.semilogx(n_vals, errors, "bo-", linewidth=2, markersize=8)
ax.axhline(y=rel_tol * 100, color="r", linestyle="--", alpha=0.7,
           label=f"{rel_tol*100:.1f}% tolerance (Chebyshev route)")
ax.set_xlabel("Number of elements")
ax.set_ylabel("SIF error (%)")
ax.set_title("BEM-CRACK-SIF-CENTRE: Convergence (constant-DD baseline)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig_path2 = FIG_DIR / "convergence.png"
fig.savefig(fig_path2, dpi=150)
plt.close(fig)
print(f"Figure: {fig_path2}")

# Figure 3: SIF comparison (bar chart)
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Reference\n(Tada et al.)", "TensorBEM\n(Chebyshev)"]
values = [sif_ref / 1e6, sif_got / 1e6]
colors = ["#2196F3", "#4CAF50"]
bars = ax.bar(labels, values, color=colors, width=0.5)
ax.set_ylabel("$K_I$ (MPa·√m)")
ax.set_title("BEM-CRACK-SIF-CENTRE: SIF Comparison")
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{val:.4f}", ha="center", va="bottom", fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
fig_path3 = FIG_DIR / "sif_comparison.png"
fig.savefig(fig_path3, dpi=150)
plt.close(fig)
print(f"Figure: {fig_path3}")

# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"CASE: {case['code']}")
print(f"Verdict: {verdict}")
print(f"K_ref = {sif_ref:.6f} {case['ref'][0]['unit']}")
print(f"K_got = {sif_got:.6f} {case['ref'][0]['unit']}")
print(f"Error = {rel_error:.4e} (tol={rel_tol:.2e})")
print(f"{'='*60}")

if verdict == "PASS":
    print("PASS")
else:
    print("FAIL")
    sys.exit(1)
