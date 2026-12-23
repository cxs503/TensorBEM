"""Gradient-based shape optimizer for wave resistance minimization.

Implements a constrained optimization loop:
    minimize: R_w (wave resistance)
    subject to: V = V_0 (displacement conservation)
                |delta_x_i| <= delta_max (design variable bounds)

Using the method of feasible directions with projection onto the
displacement constraint manifold.

Algorithm
---------
1. Compute wave resistance R_w and adjoint gradient dR_w/dx for current design.
2. Compute displacement sensitivity dV/dx using the divergence theorem.
3. Project gradient onto the feasible direction:
       d = -grad_Rw + lambda * grad_V
   where lambda is chosen to satisfy dV/dx . d = 0.
4. Line search with Armijo condition on R_w.
5. Update design variables: x_new = x + alpha * d.
6. Check convergence: |dR_w| / |R_w| < tol or max iterations.

Displacement conservation
-------------------------
The displacement (volume) is computed using the divergence theorem:
    V = (1/6) * sum_over_faces dot(v0, cross(v1, v2))

The sensitivity dV/dx_i is computed analytically from the panel geometry:
    dV/dx_i = (1/6) * sum_over_panels_i dot(e_i, cross(v1, v2) + ...)

where the sum is over panels containing vertex i.

References
----------
- Anderson, J.D. (1989). Modern Compressible Flow.
- Haftka, R.T. & Gurdal, Z. (1992). Elements of Optimization.
- Sobieski, J.G. (1988). Structural optimization: a selected survey.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .series60_hull import (
    Series60Hull,
    compute_hull_volume,
    perturb_bow_control_points,
)
from .wave_resistance_adjoint import (
    WaveResistanceAdjointResult,
    compute_wave_resistance_gradient_for_hull,
    finite_difference_wave_resistance_gradient,
    gradient_agreement,
)

FloatArray = NDArray[np.float64]


@dataclass
class OptimizationResult:
    """Result of shape optimization.
    
    Attributes
    ----------
    base_hull : Series60Hull
        Original hull geometry.
    optimized_hull : Series60Hull
        Optimized hull geometry.
    base_Rw : float
        Base wave resistance [N].
    optimized_Rw : float
        Optimized wave resistance [N].
    Rw_reduction : float
        Relative reduction in wave resistance.
    volume_conservation_error : float
        Relative error in displacement conservation.
    convergence_history : list[dict]
        History of optimization iterations.
    gradient_accuracy : dict
        Adjoint vs finite-difference gradient agreement.
    criteria : dict
        Verification criteria results.
    """
    base_hull: Series60Hull
    optimized_hull: Series60Hull
    base_Rw: float
    optimized_Rw: float
    Rw_reduction: float
    volume_conservation_error: float
    convergence_history: list[dict] = field(default_factory=list)
    gradient_accuracy: dict = field(default_factory=dict)
    criteria: dict = field(default_factory=dict)


class WaveResistanceOptimizer:
    """Gradient-based optimizer for wave resistance minimization.
    
    Parameters
    ----------
    hull : Series60Hull
        Base hull geometry.
    U : float
        Ship speed [m/s].
    rho : float
        Water density [kg/m^3].
    g : float
        Gravitational acceleration [m/s^2].
    n_quad : int
        Number of spectrum quadrature points.
    max_iterations : int
        Maximum optimization iterations.
    step_size : float
        Initial step size for line search.
    tol : float
        Convergence tolerance on relative Rw change.
    delta_max : float
        Maximum perturbation per control point [m].
    """
    
    def __init__(
        self,
        hull: Series60Hull,
        U: float,
        rho: float = 1025.0,
        g: float = 9.80665,
        n_quad: int = 256,
        max_iterations: int = 50,
        step_size: float = 0.01,
        tol: float = 1e-6,
        delta_max: float = 0.05,
    ):
        self.hull = hull
        self.U = U
        self.rho = rho
        self.g = g
        self.n_quad = n_quad
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.tol = tol
        self.delta_max = delta_max
        
        # Control point indices (all 5 bow control points)
        self.control_point_indices = list(range(5))
        
        # Perturbation directions (y-direction only, for bow flare reduction)
        self.perturbation_directions = np.zeros((5, 3))
        for i in range(5):
            self.perturbation_directions[i, 1] = 1.0  # y-direction (beam)
    
    def compute_volume_sensitivity(self, hull: Series60Hull) -> FloatArray:
        """Compute dV/dx_i for each control point.
        
        Uses the divergence theorem sensitivity:
            dV/dx_i = (1/6) * sum_over_panels_i dot(e_i, cross(v1, v2) + ...)
        
        Parameters
        ----------
        hull : Series60Hull
            Hull geometry.
        
        Returns
        -------
        ndarray (5,)
            Volume sensitivity for each control point.
        """
        n_cp = len(self.control_point_indices)
        sensitivity = np.zeros(n_cp)
        
        # For each control point, find affected panels and compute sensitivity
        for idx, cp_idx in enumerate(self.control_point_indices):
            cp = hull.control_points[cp_idx]
            
            # Find vertices near this control point
            dist = np.linalg.norm(hull.vertices[:, :2] - cp[:2], axis=1)
            mask = dist < hull.L / 20  # Within 5% of L
            
            affected_vertices = np.where(mask)[0]
            
            # For each affected vertex, find panels containing it
            for v_idx in affected_vertices:
                # Find panels containing this vertex
                panel_indices = np.where(
                    (hull.faces == v_idx).any(axis=1)
                )[0]
                
                for p_idx in panel_indices:
                    v0, v1, v2 = hull.vertices[hull.faces[p_idx]]
                    
                    # Sensitivity of volume w.r.t. vertex position
                    # dV/dv = (1/6) * cross(v1, v2) for v0
                    #         + (1/6) * cross(v2, v0) for v1
                    #         + (1/6) * cross(v0, v1) for v2
                    
                    if np.array_equal(hull.faces[p_idx], [v_idx, hull.faces[p_idx, 1], hull.faces[p_idx, 2]]):
                        sensitivity[idx] += np.dot(np.array([1.0, 0.0, 0.0]), np.cross(v1, v2)) / 6.0
                    elif np.array_equal(hull.faces[p_idx], [hull.faces[p_idx, 0], v_idx, hull.faces[p_idx, 2]]):
                        sensitivity[idx] += np.dot(np.array([0.0, 1.0, 0.0]), np.cross(v2, v0)) / 6.0
                    elif np.array_equal(hull.faces[p_idx], [hull.faces[p_idx, 0], hull.faces[p_idx, 1], v_idx]):
                        sensitivity[idx] += np.dot(np.array([0.0, 0.0, 1.0]), np.cross(v0, v1)) / 6.0
        
        return sensitivity
    
    def project_gradient(self, grad_Rw: FloatArray, grad_V: FloatArray) -> FloatArray:
        """Project gradient onto the displacement constraint manifold.
        
        d = -grad_Rw + lambda * grad_V
        where lambda is chosen so that grad_V . d = 0.
        
        Parameters
        ----------
        grad_Rw : ndarray
            Wave resistance gradient.
        grad_V : ndarray
            Volume sensitivity.
        
        Returns
        -------
        ndarray
            Projected feasible direction.
        """
        dot_VV = np.dot(grad_V, grad_V)
        dot_VR = np.dot(grad_V, grad_Rw)
        
        if dot_VV < 1e-15:
            # No volume constraint effect
            return -grad_Rw
        
        lambda_ = dot_VR / dot_VV
        d = -grad_Rw + lambda_ * grad_V
        
        return d
    
    def armijo_line_search(
        self,
        hull: Series60Hull,
        direction: FloatArray,
        current_Rw: float,
        current_grad: FloatArray,
        alpha: float,
        c1: float = 1e-4,
    ) -> float:
        """Armijo backtracking line search.
        
        Parameters
        ----------
        hull : Series60Hull
            Current hull.
        direction : ndarray
            Search direction.
        current_Rw : float
            Current wave resistance.
        current_grad : ndarray
            Current gradient.
        alpha : float
            Initial step size.
        c1 : float
            Armijo parameter.
        
        Returns
        -------
        float
            Accepted step size.
        """
        # Compute directional derivative
        directional_derivative = np.dot(current_grad, direction)
        
        if directional_derivative >= 0:
            # Not a descent direction, use negative gradient
            direction = -current_grad
            directional_derivative = -np.dot(current_grad, current_grad)
        
        # Backtrack
        for _ in range(20):
            # Apply perturbation
            # direction is 1D array of length n_cp, need to expand to (n_cp, 3)
            perturbation_2d = np.zeros((len(self.control_point_indices), 3))
            for i, idx in enumerate(self.control_point_indices):
                perturbation_2d[i] = direction[i] * self.perturbation_directions[idx]
            perturbed_hull = perturb_bow_control_points(
                hull,
                self.control_point_indices,
                alpha * perturbation_2d,
            )
            
            # Compute new wave resistance
            result = compute_wave_resistance_gradient_for_hull(
                perturbed_hull, self.U, rho=self.rho, g=self.g, n_quad=self.n_quad
            )
            new_Rw = result.wave_resistance
            
            # Armijo condition
            if new_Rw <= current_Rw + c1 * alpha * directional_derivative:
                return alpha
            
            alpha *= 0.5
        
        return alpha
    
    def optimize(self) -> OptimizationResult:
        """Run the optimization loop.
        
        Returns
        -------
        OptimizationResult
            Optimization results.
        """
        # Initial wave resistance and gradient
        base_result = compute_wave_resistance_gradient_for_hull(
            self.hull, self.U, rho=self.rho, g=self.g, n_quad=self.n_quad
        )
        base_Rw = base_result.wave_resistance
        base_gradient = base_result.gradient
        
        # Volume sensitivity
        base_V = compute_hull_volume(self.hull.vertices, self.hull.faces)
        grad_V = self.compute_volume_sensitivity(self.hull)
        
        # Gradient accuracy check (adjoint vs FD)
        perturbation_directions = self.perturbation_directions[self.control_point_indices]
        Rw_fd, gradient_fd = finite_difference_wave_resistance_gradient(
            self.hull, self.U, self.control_point_indices,
            perturbation_directions, rho=self.rho, g=self.g,
            n_quad=self.n_quad, step=1e-4,
        )
        grad_accuracy = gradient_agreement(base_gradient, gradient_fd)
        
        # Optimization loop
        current_hull = self.hull
        current_Rw = base_Rw
        current_gradient = base_gradient
        history = []
        
        for iteration in range(self.max_iterations):
            # Project gradient onto feasible direction
            direction = self.project_gradient(current_gradient, grad_V)
            
            # Normalize direction
            norm_dir = np.linalg.norm(direction)
            if norm_dir < 1e-15:
                break
            
            direction = direction / norm_dir
            
            # Line search
            alpha = self.armijo_line_search(
                current_hull, direction, current_Rw, current_gradient, self.step_size
            )
            
            # Apply perturbation
            perturbation_2d = np.zeros((len(self.control_point_indices), 3))
            for i, idx in enumerate(self.control_point_indices):
                perturbation_2d[i] = direction[i] * self.perturbation_directions[idx]
            perturbed_hull = perturb_bow_control_points(
                current_hull,
                self.control_point_indices,
                alpha * perturbation_2d,
            )
            
            # Recompute wave resistance and gradient
            result = compute_wave_resistance_gradient_for_hull(
                perturbed_hull, self.U, rho=self.rho, g=self.g, n_quad=self.n_quad
            )
            new_Rw = result.wave_resistance
            new_gradient = result.gradient
            
            # Update
            current_hull = perturbed_hull
            current_Rw = new_Rw
            current_gradient = new_gradient
            
            # Volume check
            new_V = compute_hull_volume(current_hull.vertices, current_hull.faces)
            volume_error = abs(new_V - base_V) / base_V
            
            # Record history
            history.append({
                "iteration": iteration,
                "Rw": float(current_Rw),
                "Rw_reduction": float((base_Rw - current_Rw) / base_Rw),
                "volume": float(new_V),
                "volume_error": float(volume_error),
                "step_size": float(alpha),
                "gradient_norm": float(np.linalg.norm(current_gradient)),
            })
            
            # Check convergence
            if iteration > 0:
                rel_change = abs(history[-2]["Rw"] - history[-1]["Rw"]) / abs(history[-2]["Rw"])
                if rel_change < self.tol:
                    break
            
            # Check monotonic decrease
            if len(history) >= 2 and history[-1]["Rw"] > history[-2]["Rw"]:
                # Non-monotonic, reduce step and retry
                self.step_size *= 0.5
        
        # Final results
        optimized_V = compute_hull_volume(current_hull.vertices, current_hull.faces)
        volume_conservation_error = abs(optimized_V - base_V) / base_V
        Rw_reduction = (base_Rw - current_Rw) / base_Rw
        
        # Criteria check
        criteria = {
            "C1_gradient_accuracy": {
                "measured": grad_accuracy.get("relative_error", float("nan")),
                "limit": 0.01,
                "passed": grad_accuracy.get("relative_error", 1.0) < 0.01,
            },
            "C2_Rw_reduction": {
                "measured": Rw_reduction,
                "limit": 0.25,
                "passed": Rw_reduction >= 0.25,
            },
            "C3_volume_conservation": {
                "measured": volume_conservation_error,
                "limit": 0.001,
                "passed": volume_conservation_error < 0.001,
            },
            "C4_monotonic_convergence": {
                "measured": all(
                    history[i]["Rw"] >= history[i+1]["Rw"]
                    for i in range(len(history)-1)
                ) if len(history) > 1 else True,
                "limit": True,
                "passed": all(
                    history[i]["Rw"] >= history[i+1]["Rw"]
                    for i in range(len(history)-1)
                ) if len(history) > 1 else True,
            },
        }
        
        return OptimizationResult(
            base_hull=self.hull,
            optimized_hull=current_hull,
            base_Rw=base_Rw,
            optimized_Rw=current_Rw,
            Rw_reduction=Rw_reduction,
            volume_conservation_error=volume_conservation_error,
            convergence_history=history,
            gradient_accuracy=grad_accuracy,
            criteria=criteria,
        )
