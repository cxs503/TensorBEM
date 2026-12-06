#!/usr/bin/env python3
"""BEM-EDGE-CRACK-SIF -- single-edge crack Mode-I SIF by the DD BEM.

A through-thickness single-edge crack of length ``a`` in an infinite plate
(a/W -> 0) under remote tension ``sigma`` (plane strain) has the Tada
closed form

    K_I = 1.12 * sigma * sqrt(pi * a)          (a/W -> 0)

(Tada, Paris & Irwin, *The Stress Analysis of Cracks Handbook*, 3rd ed.,
ASME Press, 2000; single-edge geometry factor
``F(a/W) = 1.12 - 0.231(a/W) + 10.55(a/W)^2 - 21.72(a/W)^3 + 30.39(a/W)^4``,
``F(0) = 1.12``).

The crack is modelled as a line of normal displacement discontinuities (DD)
``D_y(x)`` on ``[0, a]`` with the free surface at ``x = 0``.  For plane strain
the half-plane hypersingular BIE reads

    sigma_yy(x) = -E'/(4 pi) * FP int_0^a [1/(x-xi)^2 + 1/(x+xi)^2]
                                 D_y(xi) d xi = sigma

with ``E' = E / (1 - nu^2)`` and ``FP`` the Hadamard finite part.  The
``1/(x+xi)^2`` term is the image of the DD across the free surface.

Two routes are exercised:

1. **Constant-DD graded mesh** (``method="constant"``, primary): piecewise-
   constant DD on a cosine-graded mesh on ``[0, a]`` (clustered at the tip
   ``x = a``).  The SIF is ``K = E' * C * sqrt(pi/32)`` with
   ``C = mean(D/sqrt(r))`` over the last ``n_fit`` elements near the tip.
   This is the *working* route (rel. error ~1% at n >= 640).

2. **Chebyshev DD collocation** (``method="chebyshev"``, secondary): the DD
   is expanded as ``D(v) = sqrt(4-(v+1)^2) * sum c_n T_n(v)`` (shifted-
   semicircle weight, ``v = 2x/a - 1``), collocated at the roots of ``T_N``.
   *Caveat*: for the non-convolution image kernel the interior-only
   collocation is attracted to the half-ellipse ``D = 4 sigma/E' *
   sqrt(a^2-x^2)`` (which satisfies the BIE in the interior but not at the
   tip), so this route under-predicts K_I by ~10%.  It is reported as a
   documented limitation.

Reproduce:
    PYTHONPATH=src python3 benchmarks/BEM-EDGE-CRACK-SIF/run.py \
        --json benchmarks/BEM-EDGE-CRACK-SIF/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.crack_sif import (  # noqa: E402
    analytical_edge_sif,
    edge_convergence_study,
    solve_edge_crack_sif,
    tada_geometry_factor,
)

# ---------------------------------------------------------------------------
# Case parameters (from the machine-inserted spec)
# ---------------------------------------------------------------------------
SIGMA = 100.0e6       # 100 MPa remote tension
A = 0.01              # 10 mm crack length (free surface -> tip)
YOUNG = 2.0e11        # 200 GPa (steel)
POISSON = 0.3
N_PRIMARY = 1280      # primary constant-DD mesh
N_FIT = 3             # tip elements for SIF extraction (constant-DD)
N_CHEB = 8            # Chebyshev terms (secondary route)
CONV_N = [40, 80, 160, 320, 640, 1280]  # convergence ladder


def main(output_json: Path) -> None:
    t0 = time.time()

    # ---- 0. Reference verification (independent re-derivation) ----
    K_ref = analytical_edge_sif(SIGMA, A)
    K_center = SIGMA * math.sqrt(math.pi * A)          # F = 1 counterpart
    F025 = tada_geometry_factor(0.25)
    K_fw = F025 * SIGMA * math.sqrt(math.pi * A)       # a/W = 0.25 check
    ref_check = {
        "K_edge_ref_Pa_sqrt_m": K_ref,
        "K_center_counterpart_Pa_sqrt_m": K_center,
        "edge_centre_ratio": K_ref / K_center,
        "F_0_25": F025,
        "K_finite_width_0_25_Pa_sqrt_m": K_fw,
        "spec_K_edge_19851483": 19851483.0,
        "spec_K_fw_26603840": 26603840.0,
        "K_edge_spec_rel": abs(K_ref - 19851483.0) / 19851483.0,
        "K_fw_spec_rel": abs(K_fw - 26603840.0) / 26603840.0,
    }

    # ---- 1. Primary solve (constant-DD) ----
    primary = solve_edge_crack_sif(
        sigma=SIGMA, a=A, young=YOUNG, poisson=POISSON,
        n_elements=N_PRIMARY, method="constant", n_fit=N_FIT,
    )

    # ---- 2. Secondary solve (Chebyshev collocation) ----
    cheb = solve_edge_crack_sif(
        sigma=SIGMA, a=A, young=YOUNG, poisson=POISSON,
        n_elements=N_CHEB, method="chebyshev", n_terms=N_CHEB,
    )

    # ---- 3. Convergence study (constant-DD) ----
    conv = edge_convergence_study(
        SIGMA, A, YOUNG, POISSON, CONV_N, method="constant", n_fit=N_FIT,
    )

    # ---- 4. Assemble results ----
    results = {
        "case": "BEM-EDGE-CRACK-SIF",
        "description": "Single-edge crack Mode-I SIF, infinite plate (a/W -> 0), "
                       "plane strain, displacement-discontinuity BEM",
        "reference": "Tada, Paris & Irwin (2000), F(a/W)=1.12-0.231(a/W)+10.55(a/W)^2"
                     "-21.72(a/W)^3+30.39(a/W)^4, F(0)=1.12",
        "parameters": {
            "sigma_Pa": SIGMA,
            "sigma_MPa": SIGMA / 1e6,
            "a_m": A,
            "a_mm": A * 1e3,
            "E_Pa": YOUNG,
            "E_GPa": YOUNG / 1e9,
            "nu": POISSON,
            "e_prime_Pa": primary.e_prime,
            "plane": "plane strain",
        },
        "reference_check": ref_check,
        "primary_solve": {
            "method": "constant-DD",
            "n_elements": primary.n_elements,
            "n_fit": N_FIT,
            "K_ref_Pa_sqrt_m": primary.sif_ref,
            "K_ref_MPa_sqrt_m": primary.sif_ref / 1e6,
            "K_got_Pa_sqrt_m": primary.sif_got,
            "K_got_MPa_sqrt_m": primary.sif_got / 1e6,
            "rel_error": abs(primary.sif_got - primary.sif_ref) / primary.sif_ref,
            "error_pct": primary.error_pct,
            "condition_number": primary.condition_number,
            "residual_l2": primary.residual_l2,
            "tip_dd_amplitude": primary.tip_dd_amplitude,
        },
        "secondary_solve": {
            "method": "Chebyshev collocation (shifted-semicircle weight)",
            "n_terms": N_CHEB,
            "K_ref_Pa_sqrt_m": cheb.sif_ref,
            "K_got_Pa_sqrt_m": cheb.sif_got,
            "K_got_MPa_sqrt_m": cheb.sif_got / 1e6,
            "rel_error": abs(cheb.sif_got - cheb.sif_ref) / cheb.sif_ref,
            "error_pct": cheb.error_pct,
            "note": "Interior-only collocation is attracted to the half-ellipse "
                    "D = 4 sigma/E' sqrt(a^2-x^2) (satisfies the BIE in the "
                    "interior but not at the tip); under-predicts K_I by ~10%. "
                    "Documented limitation, not the primary route.",
        },
        "convergence_study": [
            {
                "n_elements": r.n_elements,
                "K_got_MPa_sqrt_m": r.sif_got / 1e6,
                "rel_error": abs(r.sif_got - r.sif_ref) / r.sif_ref,
                "error_pct": r.error_pct,
                "condition_number": r.condition_number,
            }
            for r in conv
        ],
        "finite_width_check": {
            "a_over_W": 0.25,
            "F_0_25": F025,
            "K_ref_Pa_sqrt_m": K_fw,
            "note": "Reference-only check of the Tada polynomial (F(0.25)=1.500961); "
                    "a full finite-width BEM is out of scope for this round.",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "host": platform.node(),
            "wall_s": round(time.time() - t0, 2),
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    print(f"JSON artifact: {output_json}")

    # ---- 5. Verdict ----
    primary_err = results["primary_solve"]["rel_error"]
    cheb_err = results["secondary_solve"]["rel_error"]
    tol = 0.02
    verdict = "PASS" if primary_err <= tol else "FAIL"
    print(f"\nVerdict: {verdict}")
    print(f"  K_ref = {primary.sif_ref:.6f} Pa·√m = {primary.sif_ref/1e6:.4f} MPa·√m")
    print(f"  K_got (constant-DD) = {primary.sif_got:.6f} Pa·√m = {primary.sif_got/1e6:.4f} MPa·√m")
    print(f"  rel_error (constant-DD) = {primary_err:.6f}  (tol {tol})")
    print(f"  K_got (Chebyshev) = {cheb.sif_got/1e6:.4f} MPa·√m  rel_error = {cheb_err:.6f}")
    print(f"  Reference check: F(0.25) = {F025:.6f} (spec 1.500961), "
          f"K_fw = {K_fw/1e6:.4f} MPa·√m (spec 26.604)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    main(args.json)
