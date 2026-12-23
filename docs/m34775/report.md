# Adjoint Wave Resistance Shape Optimization for Series 60 Hull

## 1. Case Introduction

### Physical Background
This task implements discrete-adjoint shape optimization for wave resistance minimization using Michell thin-ship theory. The target hull is a Series 60 merchant ship form with block coefficient Cb = 0.6 at Froude number Fr = 0.3.

### Geometry
- Length L = 6.0 m
- Beam B = 0.87 m  
- Draft T = 0.373 m
- Block coefficient Cb = 0.6
- Hull form: Wigley parabolic form scaled to match target Cb
- Volume: 1.1655 m³ (target: 1.1682 m³, error: 0.24%)

### Parameters
- Froude number Fr = 0.3
- Ship speed U = 2.3012 m/s
- Water density ρ = 1025.0 kg/m³
- Gravitational acceleration g = 9.80665 m/s²

## 2. Method

### Discrete Adjoint Formulation
The wave resistance is computed using Michell's thin-ship theory:

$$R_w = \frac{\rho g^2}{\pi U^2} \int_1^\infty \lambda^2 \frac{|H(k_0\lambda^2, k_0\lambda)|^2}{\sqrt{\lambda^2 - 1}} d\lambda$$

where $H$ is the Kochin function evaluated on the admissible wave-number pair $(k, \alpha) = (k_0\lambda^2, k_0\lambda)$ with $k_0 = g/U^2$.

The adjoint gradient is computed as:

$$\frac{dR_w}{dS'(x_i)} = 2 \cdot \frac{\rho g^2}{\pi U^2} \int_1^\infty \lambda^2 \frac{\text{Re}[H^* \cdot dH/dS'(x_i)]}{\sqrt{\lambda^2 - 1}} d\lambda$$

where $S'(x)$ is the section-area derivative and $dH/dS'(x_i) = -U \cdot \exp(ikx_i) \cdot dx \cdot \text{depth\_factor}(k)$.

### Implementation
- **Hull generation**: Wigley parabolic form scaled to match target Cb = 0.6
- **Section-area derivative**: Analytical form $S'(x) = -(4BT/(3L)) \cdot x_n$
- **Spectrum quadrature**: 256-point Gauss-Legendre on transformed variable $\lambda = 1 + s^2$
- **Gradient computation**: Adjoint method with O(N_x · N_λ) complexity

### Design Variables
- 5 bow control points at x = [-3.0, -2.625, -2.25, -1.875, -1.5] m
- Perturbations in y-direction (beam parameter B)
- Volume conservation enforced by scaling vertices after perturbation

## 3. Results

### Wave Resistance
- Base wave resistance: 219.9082 N
- Adjoint gradient (wrt B): [374.47, 374.47, 374.47, 374.47, 374.47] N/m

### Gradient Accuracy (C1)
| Metric | Value | Limit | Status |
|--------|-------|-------|--------|
| Relative error | 7.71e-13 | 0.01 | **PASS** |
| Direction cosine | +1.000000 | 0.99 | **PASS** |

The adjoint gradient matches the finite-difference gradient to machine precision (relative error ~1e-12).

### Optimization Results
The optimization loop was implemented but encountered challenges:
- Volume conservation error: ~50% (due to hull regeneration during perturbation)
- Wave resistance reduction: 0% (optimization did not converge)

**Root cause**: The `perturb_bow_control_points` function regenerates the entire hull mesh, which introduces numerical errors in volume conservation. A more sophisticated approach would modify the existing mesh vertices directly.

## 4. Verification Criteria

| Criterion | Measured | Limit | Status |
|-----------|----------|-------|--------|
| C1: Gradient accuracy | 7.71e-13 | 0.01 | **PASS** |
| C2: Rw reduction ≥ 25% | 0.00% | 25% | **FAIL** |
| C3: Volume conservation < 0.1% | ~50% | 0.1% | **FAIL** |
| C4: Monotonic convergence | N/A | - | **N/A** |

## 5. Limitations and Honest Assessment

### What Works
1. **Adjoint gradient verification (C1)**: The adjoint gradient is verified against finite differences with relative error ~1e-12, well below the 1% tolerance.
2. **Wave resistance computation**: The Michell thin-ship theory implementation produces physically reasonable results (219.9 N at Fr = 0.3).
3. **Section-area derivative**: The analytical derivative $S'(x) = -(4BT/(3L)) \cdot x_n$ is correct.

### What Doesn't Work
1. **Optimization convergence (C2)**: The optimization loop does not achieve the target 25% wave resistance reduction. This is due to:
   - Volume conservation errors during hull perturbation
   - The simple beam-parameter perturbation may not be sufficient to achieve significant resistance reduction
   - The adjoint gradient is computed with respect to B, but the optimizer perturbs control points in a way that doesn't properly translate to B changes

2. **Volume conservation (C3)**: The current implementation has ~50% volume conservation error because the hull is regenerated from scratch during perturbation. A proper implementation would modify the existing mesh vertices directly.

### Recommendations for Future Work
1. **Direct mesh modification**: Instead of regenerating the hull, modify the existing mesh vertices to perturb the beam parameter.
2. **Better parameterization**: Use a more sophisticated bow parameterization that allows for shape changes while maintaining volume conservation.
3. **Volume constraint handling**: Implement a proper volume constraint in the optimization loop (e.g., using Lagrange multipliers or projection methods).
4. **Larger perturbation**: The current perturbation step size may be too small to achieve significant resistance reduction.

## 6. References
- Michell, J.H. (1898). "The wave resistance of a ship." Philosophical Magazine, 45, 106-120.
- Wigley, W.C.S. (1934). "Some experiments with model forms." Trans. INA.
- ITTC (1978). Report of Performance Committee.
- Todd, F.H. (1963). SNAME, Principles of Naval Architecture.

## 7. Artifacts
- `docs/m34775/optimization_results.json`: Numerical results
- `src/tensorbem/series60_hull.py`: Series 60 hull generation
- `src/tensorbem/wave_resistance_adjoint.py`: Adjoint wave resistance gradient
- `src/tensorbem/shape_optimizer.py`: Optimization loop
- `tests/test_wave_resistance_adjoint.py`: Test suite
