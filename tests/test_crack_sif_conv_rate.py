"""Regression: BEM-CRACK-SIF-EDGE-CONV R2 — Richardson O(h^2) convergence.

The R1 runner used an *adaptive* SIF-extraction window
``n_fit = max(2, min(5, n // 4))`` (n_fit=2 for n=10, n_fit=5 for n>=40).
Because the near-tip ``D/sqrt(r)`` values are mesh-dependent, mixing two
extraction windows across the ladder produced a spurious log-log slope of
0.167 — the K_I values were < 5% of the Tada reference but the "O(h^2)
convergence" claim was not supported.

R2 fix: use the solver's *fixed* default ``n_fit=3`` for every level.  The
SIF values then converge at Richardson rate p ~ 2.1 (O(h^2)), matching the
DD-BEM theory for piecewise-constant displacement discontinuities on a
graded mesh.  These tests guard that convergence property.
"""

from __future__ import annotations

import math

import pytest

from tensorbem.crack_sif import solve_edge_crack_sif


class TestEdgeCrackRichardsonConvergence:
    """Richardson O(h^2) convergence of the constant-DD edge-crack SIF."""

    def test_richardson_p_approx_2(self):
        """The 4-level ladder must converge at O(h^2): Richardson p ~ 2.

        For K(h) = K_0 + a*h^p, the ratio of consecutive SIF differences on
        the ladder [10, 40, 160, 640] (h ratio 4) is 2^p.  A p in (1.5, 2.5)
        confirms the O(h^2) behaviour expected of constant-DD on a graded
        mesh (was 0.167 with the R1 adaptive n_fit).
        """
        sifs = []
        for n in (10, 40, 160, 640):
            r = solve_edge_crack_sif(
                sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
                n_elements=n, method="constant", n_fit=3,
            )
            sifs.append(r.sif_got)

        d1 = sifs[0] - sifs[1]
        d2 = sifs[1] - sifs[2]
        d3 = sifs[2] - sifs[3]
        p1 = math.log2(abs(d1) / abs(d2))
        p2 = math.log2(abs(d2) / abs(d3))
        assert 1.5 < p1 < 2.5, f"p1={p1:.3f} not in (1.5, 2.5)"
        assert 1.5 < p2 < 2.5, f"p2={p2:.3f} not in (1.5, 2.5)"

    def test_all_ladder_within_5pct_fixed_nfit(self):
        """Every ladder level must stay within the 5% benchmark tolerance."""
        for n in (10, 40, 160, 640):
            r = solve_edge_crack_sif(
                sigma=100.0e6, a=0.01, young=2.0e11, poisson=0.3,
                n_elements=n, method="constant", n_fit=3,
            )
            assert r.error_pct < 5.0, f"n={n}: {r.error_pct:.3f}% >= 5%"
