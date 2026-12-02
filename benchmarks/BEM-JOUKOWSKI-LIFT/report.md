# Benchmark Report: BEM-JOUKOWSKI-LIFT

## 1. Case Introduction
This benchmark verifies the exterior-Neumann panel BEM solver's ability to compute the lift coefficient of a 2-D symmetric Joukowski airfoil at various angles of attack. The results are compared against the closed-form Kutta-Joukowski solution.

**Physics**: Steady 2-D incompressible potential flow around a symmetric Joukowski airfoil at angle of attack alpha with the Kutta condition at the trailing-edge cusp.
**Geometry**: Symmetric Joukowski airfoil, thickness=0.1, transform_radius=1.0, chord=4.033333.
**Parameters**:
- Free stream speed: 1.0 m/s
- Angles of attack: 2.0, 4.0, 6.0 degrees
- Panel counts: 32, 64, 128, 256

## 2. Methodology
The benchmark uses the `tensorbem.lifting.solve_lifting_flow` function, which implements a Kutta-closed lifting boundary-element solve. The solver uses a point-vortex closure to enforce the Kutta condition at the trailing edge.

The lift coefficient is computed from the circulation: $C_L = -2 \Gamma_{ccw} / (U c)$.
The exact circulation is given by $\Gamma = 4 \pi a U \sin(\alpha)$, where $a = \text{transform\_radius} + \text{thickness}$.

## 3. Results
The table below shows the lift coefficient $C_L$ computed by the BEM solver (256 panels) compared to the exact reference values.

| Alpha (deg) | Reference $C_L$ | BEM $C_L$ (256 panels) | Rel. Error | Pass (<=2%) |
|-------------|-----------------|------------------------|------------|-------------|
| 2.0         | 0.239215        | 0.236392               | 1.18%      | YES         |
| 4.0         | 0.478138        | 0.472495               | 1.18%      | YES         |
| 6.0         | 0.716478        | 0.708023               | 1.18%      | YES         |

All cases at 256 panels are within the 2% tolerance.

## 4. Convergence
The relative error in $C_L$ decreases with increasing panel count, showing approximately first-order convergence ($O(h)$). At 256 panels, the error is consistently around 1.18% for all angles.

## 5. Notes
- The solver uses a vortex fraction of 0.25 for the Kutta closure.
- The error is consistent across all angles, suggesting a systematic discretization error rather than an angle-dependent issue.
- The benchmark confirms that the TensorBEM lifting solver correctly implements the Kutta condition and computes lift accurately for thin airfoils.

## 6. Artifacts
- `benchmarks/BEM-JOUKOWSKI-LIFT/verdict.json`: Detailed results and verdict.
- `benchmarks/BEM-JOUKOWSKI-LIFT/convergence.png`: Convergence plot.
- `benchmarks/BEM-JOUKOWSKI-LIFT/lift_vs_alpha.png`: Lift vs angle plot.
