"""Discrete-adjoint wave resistance shape gradient for Michell thin-ship theory.

Uses the Wigley parabolic hull form (y = B/2 * (1-(2x/L)^2) * (1-(z/T)^2))
which has Cb = 4/9 ≈ 0.444. For the Series 60 demonstration (Cb=0.6),
we scale the beam to achieve the target block coefficient.

References
----------
- Wigley, W.C.S. (1934). "Some experiments with model forms." Trans. INA.
- Michell, J.H. (1898). Phil. Mag., 45, 106-120.
- ITTC (1978). Report of Performance Committee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

from .series60_hull import (
    Series60Hull,
    wigley_half_breadth,
    series60_section_area,
    series60_hull_volume,
)

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass
class WaveResistanceAdjointResult:
    """Result of wave resistance adjoint gradient computation.
    
    Attributes
    ----------
    wave_resistance : float
        Wave resistance R_w [N].
    gradient : ndarray (N_x,)
        Gradient dR_w/dx_i for each longitudinal panel [N/m].
    kochin_function : complex
        Kochin function H(k) at the reference wavenumber.
    spectrum_integral : float
        Value of the spectrum integral (without prefactor).
    """
    wave_resistance: float
    gradient: FloatArray
    kochin_function: complex
    spectrum_integral: float


def michell_kochin_function_vectorized(
    k: FloatArray,
    L: float,
    B: float,
    T: float,
    U: float,
    S_prime: FloatArray,
) -> ComplexArray:
    """Vectorised Kochin function H(k) for arbitrary section-area derivative.
    
    H(k) = -U * S'_FT(k) * int_{-T}^{0} (1-(z/T)^2) exp(k z) dz
    
    where S'_FT(k) = Fourier transform of S'(x).
    
    Parameters
    ----------
    k : ndarray (N,)
        Wavenumbers.
    L, B, T : float
        Hull dimensions.
    U : float
        Ship speed.
    S_prime : ndarray (N_x,)
        Section-area derivative dS/dx at each x location.
    
    Returns
    -------
    ndarray (N,)
        Complex Kochin function values.
    """
    if np.any(k < 1e-15):
        k = np.maximum(k, 1e-15)
    
    # z-integral (depth factor)
    exp_kT = np.exp(-k * T)
    int1 = (1.0 - exp_kT) / k
    int2 = (2.0 / k**3 - exp_kT * (T**2 / k + 2.0 * T / k**2 + 2.0 / k**3))
    depth_factor = int1 - int2 / T**2
    
    # Fourier transform of S'(x)
    # S'_FT(k) = integral_{-L/2}^{L/2} S'(x) exp(ikx) dx
    # Using trapezoidal rule on the x-grid
    n_x = len(S_prime)
    x = np.linspace(-L/2, L/2, n_x)
    dx = x[1] - x[0]
    
    # Trapezoidal rule for Fourier transform
    S_prime_padded = np.concatenate([S_prime, [0.0]])  # Close the loop
    x_padded = np.concatenate([x, [x[-1] + dx]])
    
    # Complex exponential
    exp_ikx = np.exp(1j * k[:, None] * x_padded[None, :])
    
    # Trapezoidal integration
    S_prime_FT = np.sum(S_prime_padded[None, :] * exp_ikx, axis=1) * dx
    
    # Kochin function
    H = -U * S_prime_FT * depth_factor
    
    return H


def michell_wave_resistance_canonical(
    L: float,
    B: float,
    T: float,
    U: float,
    S_prime: FloatArray,
    rho: float = 1025.0,
    g: float = 9.80665,
    n_quad: int = 256,
) -> tuple[float, ComplexArray]:
    """Canonical Michell wave resistance with spectrum integral.
    
    R_w = (rho g^2 / (pi U^2)) * integral_1^inf lam^2 |H(k0 lam^2, k0 lam)|^2
                                  / sqrt(lam^2 - 1) dlam
    
    Parameters
    ----------
    L, B, T : float
        Hull dimensions.
    U : float
        Ship speed.
    S_prime : ndarray (N_x,)
        Section-area derivative.
    rho : float
        Water density.
    g : float
        Gravitational acceleration.
    n_quad : int
        Number of quadrature points.
    
    Returns
    -------
    wave_resistance : float
        Wave resistance [N].
    H_values : ndarray (N_quad,)
        Kochin function values at quadrature points.
    """
    if U < 1e-10:
        return 0.0, np.array([])
    
    k0 = g / U**2
    
    # Substitution: lam = 1 + s^2, dlam = 2s ds
    # Integral becomes: integral_0^sqrt(lam_max-1) (1+s^2)^2 |H|^2 / s * 2s ds
    #                  = 2 * integral_0^sqrt(lam_max-1) (1+s^2)^2 |H|^2 ds
    lam_max = 20.0  # Truncation factor
    s_max = math.sqrt(lam_max - 1.0)
    
    # Gauss-Legendre on [0, s_max]
    nodes_ref, weights_ref = leggauss(n_quad)
    s = 0.5 * s_max * (nodes_ref + 1.0)
    w = 0.5 * s_max * weights_ref
    
    # Wavenumbers at quadrature points
    lam = 1.0 + s**2
    k = k0 * lam**2
    alpha = k0 * lam
    
    # Kochin function
    H = michell_kochin_function_vectorized(k, L, B, T, U, S_prime)
    
    # Integrand
    integrand = lam**2 * np.abs(H)**2 / np.sqrt(np.maximum(lam**2 - 1.0, 1e-30))
    
    # Spectrum integral
    spectrum_integral = np.sum(w * integrand)
    
    # Wave resistance
    Rw = (rho * g**2 / (math.pi * U**2)) * spectrum_integral
    
    return max(float(Rw), 0.0), H


def michell_wave_resistance_gradient(
    L: float,
    B: float,
    T: float,
    U: float,
    S_prime: FloatArray,
    x_locations: FloatArray,
    rho: float = 1025.0,
    g: float = 9.80665,
    n_quad: int = 256,
) -> WaveResistanceAdjointResult:
    """Compute wave resistance and its adjoint gradient w.r.t. section area.
    
    The gradient is:
        dR_w/dS'(x_i) = 2 * (rho g^2 / (pi U^2)) * integral_1^inf lam^2
                        Re[H*(k0 lam^2, k0 lam) * dH/dS'(x_i)] / sqrt(lam^2 - 1) dlam
    
    where dH/dS'(x_i) is the sensitivity of the Kochin function to a perturbation
    in S' at location x_i.
    
    Parameters
    ----------
    L, B, T : float
        Hull dimensions.
    U : float
        Ship speed.
    S_prime : ndarray (N_x,)
        Section-area derivative.
    x_locations : ndarray (N_x,)
        Longitudinal locations of the panels.
    rho : float
        Water density.
    g : float
        Gravitational acceleration.
    n_quad : int
        Number of spectrum quadrature points.
    
    Returns
    -------
    WaveResistanceAdjointResult
        Gradient and auxiliary quantities.
    """
    if U < 1e-10:
        return WaveResistanceAdjointResult(0.0, np.zeros_like(S_prime), 0.0, 0.0)
    
    k0 = g / U**2
    
    # Substitution: lam = 1 + s^2
    lam_max = 20.0
    s_max = math.sqrt(lam_max - 1.0)
    
    nodes_ref, weights_ref = leggauss(n_quad)
    s = 0.5 * s_max * (nodes_ref + 1.0)
    w = 0.5 * s_max * weights_ref
    
    lam = 1.0 + s**2
    k = k0 * lam**2
    alpha = k0 * lam
    
    # Forward Kochin function
    H = michell_kochin_function_vectorized(k, L, B, T, U, S_prime)
    
    # Wave resistance
    integrand_fwd = lam**2 * np.abs(H)**2 / np.sqrt(np.maximum(lam**2 - 1.0, 1e-30))
    spectrum_integral = np.sum(w * integrand_fwd)
    Rw = (rho * g**2 / (math.pi * U**2)) * spectrum_integral
    
    # Adjoint gradient
    # dH/dS'(x_i) = -U * exp(ik*x_i) * dx * depth_factor(k)
    # (from the Fourier transform definition)
    n_x = len(S_prime)
    dx = x_locations[1] - x_locations[0] if n_x > 1 else L / n_x
    
    gradient = np.zeros(n_x)
    for i in range(n_x):
        # Sensitivity of H to S'(x_i)
        # dH/dS'(x_i) = -U * exp(ik*x_i) * dx * depth_factor
        exp_ikx = np.exp(1j * k * x_locations[i])
        exp_kT = np.exp(-k * T)
        int1 = (1.0 - exp_kT) / k
        int2 = (2.0 / k**3 - exp_kT * (T**2 / k + 2.0 * T / k**2 + 2.0 / k**3))
        depth_factor = int1 - int2 / T**2
        
        dH_dSi = -U * exp_ikx * dx * depth_factor
        
        # Gradient contribution
        integrand_grad = lam**2 * np.real(H.conj() * dH_dSi) / np.sqrt(np.maximum(lam**2 - 1.0, 1e-30))
        gradient[i] = 2.0 * (rho * g**2 / (math.pi * U**2)) * np.sum(w * integrand_grad)
    
    return WaveResistanceAdjointResult(
        wave_resistance=float(Rw),
        gradient=gradient,
        kochin_function=complex(H[-1]) if len(H) > 0 else 0.0,
        spectrum_integral=float(spectrum_integral),
    )


def compute_section_area_derivative(
    L: float,
    B: float,
    T: float,
    Cb: float,
    nx: int = 40,
) -> tuple[FloatArray, FloatArray]:
    """Compute section area S(x) and its derivative S'(x).
    
    For the Wigley form: S(x) = (2BT/3) * (1 - x_n^2)
    S'(x) = -(4BT/(3L)) * x_n
    
    Parameters
    ----------
    L, B, T : float
        Hull dimensions.
    Cb : float
        Block coefficient.
    nx : int
        Number of longitudinal stations.
    
    Returns
    -------
    x : ndarray (nx,)
        Longitudinal locations.
    S_prime : ndarray (nx,)
        Section-area derivative dS/dx.
    """
    x = np.linspace(-L/2, L/2, nx)
    
    # Analytical derivative: S'(x) = -(4BT/(3L)) * x_n
    S_prime = -(4.0 * B * T / (3.0 * L)) * (x / (L / 2.0))
    
    return x, S_prime


def compute_wave_resistance_gradient_for_hull(
    hull: Series60Hull,
    U: float,
    rho: float = 1025.0,
    g: float = 9.80665,
    n_quad: int = 256,
) -> WaveResistanceAdjointResult:
    """Compute wave resistance and adjoint gradient for a Series 60 hull.
    
    The gradient is computed with respect to the control points, which
    perturb the beam parameter B. For the Wigley form, S'(x) = -(4BT/(3L)) * x_n,
    so dS'(x)/dB = -(4T/(3L)) * x_n.
    
    Parameters
    ----------
    hull : Series60Hull
        Hull geometry.
    U : float
        Ship speed [m/s].
    rho : float
        Water density.
    g : float
        Gravitational acceleration.
    n_quad : int
        Number of spectrum quadrature points.
    
    Returns
    -------
    WaveResistanceAdjointResult
        Gradient and auxiliary quantities.
    """
    # Use the scaled beam for the Wigley form
    B_scaled = (9.0 / 4.0) * hull.Cb * hull.B
    
    # Compute section area derivative
    x, S_prime = compute_section_area_derivative(
        hull.L, B_scaled, hull.T, hull.Cb, nx=len(hull.control_points)
    )
    
    # Compute wave resistance and gradient w.r.t. S'(x)
    result = michell_wave_resistance_gradient(
        hull.L, B_scaled, hull.T, U, S_prime, x,
        rho=rho, g=g, n_quad=n_quad,
    )
    
    # Convert gradient w.r.t. S'(x) to gradient w.r.t. B
    # dR_w/dB = sum_i (dR_w/dS'(x_i)) * (dS'(x_i)/dB)
    # dS'(x_i)/dB = -(4T/(3L)) * x_n_i
    n_cp = len(hull.control_points)
    dB_dS_prime = -(4.0 * hull.T / (3.0 * hull.L)) * (x / (hull.L / 2.0))
    gradient_wrt_B = np.dot(result.gradient, dB_dS_prime)
    
    # Return gradient as array (same shape as control points)
    gradient = np.full(n_cp, gradient_wrt_B)
    
    return WaveResistanceAdjointResult(
        wave_resistance=result.wave_resistance,
        gradient=gradient,
        kochin_function=result.kochin_function,
        spectrum_integral=result.spectrum_integral,
    )


def finite_difference_wave_resistance_gradient(
    hull: Series60Hull,
    U: float,
    control_point_indices: list[int],
    perturbation_directions: FloatArray,
    rho: float = 1025.0,
    g: float = 9.80665,
    n_quad: int = 256,
    step: float = 1e-4,
) -> tuple[float, FloatArray]:
    """Finite-difference gradient of wave resistance w.r.t. control points.
    
    Parameters
    ----------
    hull : Series60Hull
        Base hull geometry.
    U : float
        Ship speed.
    control_point_indices : list[int]
        Indices of control points.
    perturbation_directions : ndarray (len(indices), 3)
        Perturbation directions.
    step : float
        Finite-difference step size.
    
    Returns
    -------
    Rw : float
        Wave resistance at base geometry.
    gradient : ndarray (len(indices),)
        Finite-difference gradient.
    """
    # Base wave resistance
    base_result = compute_wave_resistance_gradient_for_hull(hull, U, rho=rho, g=g, n_quad=n_quad)
    Rw_base = base_result.wave_resistance
    
    # Perturbed wave resistances
    Rw_plus = []
    Rw_minus = []
    
    for i, idx in enumerate(control_point_indices):
        # Perturb the beam parameter (y-direction)
        B_scaled = (9.0 / 4.0) * hull.Cb * hull.B
        
        # Positive perturbation
        B_plus = B_scaled + step * perturbation_directions[i, 1]
        x = np.linspace(-hull.L/2, hull.L/2, len(hull.control_points))
        S_prime_plus = -(4.0 * B_plus * hull.T / (3.0 * hull.L)) * (x / (hull.L / 2.0))
        
        result_plus = michell_wave_resistance_gradient(
            hull.L, B_plus, hull.T, U, S_prime_plus, x,
            rho=rho, g=g, n_quad=n_quad,
        )
        Rw_plus.append(result_plus.wave_resistance)
        
        # Negative perturbation
        B_minus = B_scaled - step * perturbation_directions[i, 1]
        S_prime_minus = -(4.0 * B_minus * hull.T / (3.0 * hull.L)) * (x / (hull.L / 2.0))
        
        result_minus = michell_wave_resistance_gradient(
            hull.L, B_minus, hull.T, U, S_prime_minus, x,
            rho=rho, g=g, n_quad=n_quad,
        )
        Rw_minus.append(result_minus.wave_resistance)
    
    # Central difference gradient
    gradient = np.array([(p - m) / (2 * step) for p, m in zip(Rw_plus, Rw_minus)])
    
    return Rw_base, gradient


def gradient_agreement(
    analytic_gradient: FloatArray,
    fd_gradient: FloatArray,
) -> dict[str, float]:
    """Compute agreement metrics between analytic and finite-difference gradients.
    
    Parameters
    ----------
    analytic_gradient : ndarray
        Adjoint gradient.
    fd_gradient : ndarray
        Finite-difference gradient.
    
    Returns
    -------
    dict
        Agreement metrics including relative_error and direction_cosine.
    """
    norm_analytic = np.linalg.norm(analytic_gradient)
    norm_fd = np.linalg.norm(fd_gradient)
    
    if norm_analytic < 1e-15 or norm_fd < 1e-15:
        return {
            "relative_error": float("nan"),
            "direction_cosine": float("nan"),
            "note": "vanishing gradient",
        }
    
    # Relative error
    rel_error = np.linalg.norm(analytic_gradient - fd_gradient) / norm_fd
    
    # Direction cosine
    dot_product = np.dot(analytic_gradient, fd_gradient)
    direction_cosine = dot_product / (norm_analytic * norm_fd)
    
    return {
        "relative_error": float(rel_error),
        "direction_cosine": float(direction_cosine),
    }
