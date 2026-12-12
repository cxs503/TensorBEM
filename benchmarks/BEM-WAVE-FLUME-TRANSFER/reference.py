"""Independent references for the BEM-WAVE-FLUME-TRANSFER case.

Nothing in this module imports :mod:`tensorbem`: every formula is re-derived
here from scratch (plain ``math``) so that the audited reference values are an
*independent* check of the library, not a copy of it.  The library routes live
in ``run.py``.

Physics
-------
Constant-depth flume of depth ``h``; a vertical piston wavemaker drives the
wall with a uniform horizontal velocity; ``S`` is the stroke amplitude and
``H`` the height (twice the amplitude) of the progressive wave radiated
downstream.  The dimensionless transfer function is ``H/S``.

Linear (Biesel-Havelock) wavemaker theory gives, for a piston,

    H/S = 4 sinh^2(kh) / (2kh + sinh 2kh),      omega^2 = g k tanh(kh)

(``Havelock 1929``; ``Biesel & Suquet 1951``; ``Dean & Dalrymple 1991``,
ch. 6).  The dispersion relation is the finite-depth one: in a flume of depth
``h`` the wavenumber follows ``omega^2 = g k tanh(kh)``, *not* the deep-water
``k = omega^2 / g``.

Anchor-spec audit
------------------
The anchor design sheet handed this case a locator formula

    H_design = 2 sinh(kh) / [kh sinh(2kh) + 2kh + sinh(2kh)]
               * (1 - cosh(k h_p) / cosh(kh)),          h_p = 0.5 h

together with three reference numbers.  That expression is *not* the
Biesel-Havelock piston transfer function (the classical denominator is
``2kh + sinh 2kh``; the extra ``kh sinh(2kh)`` term and the
``(1 - cosh(k h_p)/cosh(kh))`` factor belong to no classical wavemaker
result).  The audit in ``run.py`` shows that the three numbers handed over are
reproduced to <= 0.4 % by evaluating *this* expression with the **deep-water**
wavenumber ``k = omega^2 / g`` -- i.e. the design sheet silently dropped the
``tanh(kh)`` of the finite-depth dispersion relation.  Both the formula and the
numbers are recorded in the case files so the defect stays visible.
"""

from __future__ import annotations

import math

GRAVITY = 9.80665
DEFAULT_DEPTH = 1.0
PISTON_SUBMERGENCE_RATIO = 0.5


# --------------------------------------------------------------------------
# Dispersion relation
# --------------------------------------------------------------------------
def dispersion_k(omega: float, depth: float = DEFAULT_DEPTH, g: float = GRAVITY) -> float:
    """Finite-depth wavenumber ``k`` from ``omega^2 = g k tanh(k h)``.

    Own bisection implementation (no library call), so that the audited
    reference does not inherit the library's dispersion solver.
    """
    omega = float(omega)
    depth = float(depth)
    if omega <= 0.0 or depth <= 0.0:
        raise ValueError("omega and depth must be positive")
    target = omega * omega / g
    lo, hi = 1e-12, 1e4
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if mid * math.tanh(mid * depth) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def deep_water_k(omega: float, g: float = GRAVITY) -> float:
    """Deep-water wavenumber ``k = omega^2 / g`` (the anchor sheet's implicit choice)."""
    return float(omega) * float(omega) / g


# --------------------------------------------------------------------------
# Closed-form transfer functions
# --------------------------------------------------------------------------
def biesel_piston(kh: float) -> float:
    """Biesel-Havelock piston transfer function ``H/S``."""
    kh = float(kh)
    return 4.0 * math.sinh(kh) ** 2 / (2.0 * kh + math.sinh(2.0 * kh))


def biesel_flap(kh: float) -> float:
    """Biesel-Havelock bed-hinged flap transfer function ``H/S``."""
    kh = float(kh)
    return (
        4.0
        * math.sinh(kh)
        * (math.sinh(kh) + (1.0 - math.cosh(kh)) / kh)
        / (2.0 * kh + math.sinh(2.0 * kh))
    )


def designer_formula(
    omega: float,
    depth: float = DEFAULT_DEPTH,
    *,
    g: float = GRAVITY,
    submergence_ratio: float = PISTON_SUBMERGENCE_RATIO,
    wavenumber: str = "finite_depth",
) -> float:
    """The anchor sheet's locator expression, evaluated with a chosen dispersion.

    ``wavenumber='finite_depth'`` uses ``omega^2 = g k tanh(kh)``;
    ``wavenumber='deep_water'`` uses ``k = omega^2 / g`` (which is what the
    anchor sheet's reference numbers were computed with).
    """
    if wavenumber == "finite_depth":
        k = dispersion_k(omega, depth, g)
    elif wavenumber == "deep_water":
        k = deep_water_k(omega, g)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError("wavenumber must be 'finite_depth' or 'deep_water'")
    kh = k * depth
    hp = submergence_ratio * depth
    denominator = kh * math.sinh(2.0 * kh) + 2.0 * kh + math.sinh(2.0 * kh)
    return (
        2.0
        * math.sinh(kh)
        / denominator
        * (1.0 - math.cosh(k * hp) / math.cosh(kh))
    )


# --------------------------------------------------------------------------
# Limiting cases (physics cross-checks of the closed form)
# --------------------------------------------------------------------------
def long_wave_limit_error(kh: float = 1e-3) -> float:
    """Relative error of ``H/S -> kh`` (piston mass balance) at small ``kh``."""
    return abs(biesel_piston(kh) - kh) / kh


def deep_water_limit_error(kh: float = 60.0) -> float:
    """Relative error of ``H/S -> 2`` (deep water) at large ``kh``."""
    return abs(biesel_piston(kh) - 2.0) / 2.0


def transverse_first_mode_omega(width: float, depth: float = DEFAULT_DEPTH, g: float = GRAVITY) -> float:
    """Angular frequency of the first transverse mode of a flume of width ``W``.

    ``omega_n^2 = g (n pi / W) tanh(n pi h / W)``; quoted in the report because
    the 1-D (per-unit-width) Biesel-Havelock theory ignores transverse effects.
    """
    npi = math.pi / float(width)
    return math.sqrt(g * npi * math.tanh(npi * depth))
