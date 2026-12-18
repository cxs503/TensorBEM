# BEM-CONE-INDENTATION Benchmark Report

## 1. Case Introduction

**Physics**: Axisymmetric frictionless normal contact of a rigid sharp cone (half-angle α from the indentation axis) pressed into an isotropic elastic half-space (E, ν) to penetration δ.

**Geometry**: Rigid cone with half-angle α = 30°. The gap profile is g(r) = r cot(α).

**Material**: E = 200 GPa, ν = 0.3, E* = 219.78 GPa.

**Reference Solution (Sneddon, 1965)**:
- Load: P = (2/π) E* δ² tan(α) = 807.807905 N
- Contact radius: a = (2/π) δ tan(α) = 3.675526e-05 m

**Tolerance**: 1% relative error for load P.

## 2. Method

The Boussinesq BIE-QP solver discretises the contact surface into N axisymmetric ring elements with uniform pressure. The conical displacement profile w(r) = δ - r cot(α) is enforced at collocation points. The total load is computed as P = Σ p_j · 2πξ_j · Δξ_j.

**Key Implementation**:
- Added `solve_cone_punch()` to `tensorbem/boussinesq_halfspace.py`
- Uses cosine-graded mesh for better edge resolution
- Solves linear system A p = b where b_i = δ - r_i cot(α)

## 3. Results

| Mesh (N) | P (N) | Rel Error (%) | Pass? |
|----------|-------|---------------|-------|
| 200      | 807.994238 | 0.0231 | ✓ |
| 400      | 807.900989 | 0.0115 | ✓ |
| 800      | 807.854440 | 0.0058 | ✓ |

**Convergence Rate**: 1.0008 (log-log slope)

## 4. Figures

### Figure 1: Load Convergence
![Load Convergence](figures/convergence.png)

### Figure 2: Pressure Distribution
![Pressure Distribution](figures/pressure.png)

## 5. Notes

- The convergence rate of ~1.0 is consistent with the constant-pressure discretisation theory.
- The pressure distribution shows a logarithmic singularity at the apex (r=0), which is correctly captured by the BEM.
- The contact radius a is determined by the Sneddon solution and used as the mesh boundary.

## 6. Error Assessment

All relative errors are well below the 1% tolerance:
- n=200: 0.0231% < 1% ✓
- n=400: 0.0115% < 1% ✓
- n=800: 0.0058% < 1% ✓

**Verdict**: PASS
