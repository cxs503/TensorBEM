# ADNUM C18 — matched directional shape derivatives of Rankine BEM added mass

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorBEM main b82a6df596e6e68d8ecf12de7e298964cc4f2020. Classical numerical methods only.

## Formulation and reusable asset

The existing NumPy shape_gradient implementation provides fixed-topology discrete adjoint shape gradients for a constant triangular-panel Rankine BEM. The new opt-in Torch FP64 reference module shape_directional_ad.added_mass_directional returns the value and derivative along a specified vertex direction, not a full vertex gradient. Preserve the existing quadrature transcription, not the separate exact-solid-angle production operator. Existing NumPy path/default unchanged, Torch is an optional extra.

Given vertices v, fixed faces and direction d, the parameter is v(t)=v+t*d. Solve M phi=-S m, M=I/2-D, m=n dot e_i, A=w^T phi with w=-rho m area. S,D use the same unit-triangle quadrature and line quadrature rules exported by shape_gradient. D sign follows actual existing assembly: +n_j dot (x_i-y)/(4 pi r^3). Self single layer splits each triangle about its centroid; radial singularity cancels analytically in Duffy coordinates. Self double layer is identically zero. Mask self distances before division, not after forming a singular integrand.

Analytic path manually differentiates area, unit normal, quadrature positions, Duffy self terms and off-diagonal integrals. dphi=M^-1(-dS*m-S*dm+dD*phi), dA=dw^T*phi+w^T*dphi. AD path applies torch.func.jvp to the same Torch forward value including the solve. FD path computes the unperturbed value and two independently perturbed values, validates perturbed mesh geometry and uses central difference. No full dense geometry Jacobian is assembled; S,D and analytic directional matrices are still dense in panel indices. Target-row blocking limits quadrature intermediates. Device argument is an opt-in interface, not an accelerator qualification.

## Reproduction and provenance

```sh
python -m pip install -e '.[dev,autodiff]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_shape_directional_ad.py
python examples/adnum_c18.py --output c18_evidence.json
python examples/adnum_c18.py --memory --output c18_memory.json
base64 -d docs/research/adnum_c18_cpu_evidence.json.gz.b64 | gzip -d > original.json
base64 -d docs/research/adnum_c18_memory.json.gz.b64 | gzip -d > memory_original.json
```

Local isolated source replay, not full checkout: container DNS could not resolve GitHub. New module, tests and benchmark Git blobs match local executed files exactly. Replay includes copied original icosphere and quadrature-rule functions, essential TriangleMesh validation/properties in an explicitly reduced local class, and independently reconstructed NumPy forward quadrature formula matching the source. The existing full NumPy adjoint was not run locally. On full checkout the tests/benchmark import the actual production TriangleMesh and shape_gradient.added_mass_value; this direct integration and existing tests still require CI/independent execution. Do not mislabel the local NumPy replay as full-repository parity.

CPU AMD EPYC 9V74, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, FP64, one thread. 12 local tests passed (18 upstream Torch JIT deprecation warnings). Raw measured JSON preserved losslessly, decoded SHA256 094560e97ef7efe8b8c5e053ec915ccd2f74897e298170e501c5dd396871af8b; memory SHA256 6cb596f2032f222d0d0625c2b4818738230edf89a76cbc63fe644d6d230a3e0e. All numbers below are measured or computed from these raw records.

## Directional cost and correctness

Stretched icospheres (axes 1.6,1,.7), surge, density 1, quadrature order 6, deterministic seeded vertex directions (seed 42, random normal times .1, separate mesh samples). One warmup then five timings per method/configuration, 45 measured calls, all pass gates relative derivative difference <1e-6 and value difference <1e-10 against NumPy replay. Tests additionally exercise all three translational modes, block size 1 versus 20, translation invariance, disabled AD for analytic/FD, and degenerate FD perturbation rejection.

|Panels|Analytic ms|FD ms|AD-JVP ms|AD/analytic|
|---:|---:|---:|---:|---:|
|20|2.241012|3.434933|6.068749|2.71|
|80|25.711691|29.241116|31.587306|1.23|
|320|417.023025|520.635337|540.891750|1.30|

Maximum relative derivative difference AD vs analytic 5.4352e-16; FD vs analytic 2.1677e-10 (fixed t-step 1e-5). Maximum relative value difference vs independent NumPy replay 1.4567e-16. All 15 independent NumPy central-difference sweep records retained; at 320 panels steps 1e-3/1e-4/1e-5/1e-6/1e-7 errors 8.994e-7/9.003e-9/2.168e-10/1.128e-9/2.354e-8. Smaller step is not always better. AD remains slower than analytic and FD in this measured single-direction comparison. Do not compare to the legacy full vertex-gradient runtime or to scalar forward+reverse 3x budget: scope/output differ.

## Independent continuous sphere reference

Sphere radius 1, density 1. Translational added mass A=2 pi R^3/3 and derivative along uniform radial scaling =3A=2 pi R^3. Order 8 quadrature.

|Panels|Computed A|AD scale derivative|Relative continuous reference error|
|---:|---:|---:|---:|
|20|1.5442536772|4.6327610316|26.2673%|
|80|1.9300765627|5.7902296880|7.8456%|
|320|2.0517952777|6.1553858330|2.0340%|

Scaling identity dA=3A has zero recorded defect at all three levels. Coarse discretizations do not satisfy a 5% continuous accuracy gate; finest passes. AD differentiates the discretized quantity, not the analytic sphere solution. This distinguishes derivative consistency from physical discretization accuracy. Refinement changes geometry and collocation error together; do not claim a separately isolated quadrature order.

## RSS high-water probe

Independent Linux processes, three 20-panel warmups, target mesh prepared before baseline, one probe per method/size. Report increments and full process peaks, not exact tensor allocator or full simulation memory.

|Panels|Method|Increment MiB|Total peak MiB|
|---:|---|---:|---:|
|80|analytic|8.250|266.758|
|80|FD|5.688|262.941|
|80|AD|9.742|328.867|
|320|analytic|47.625|306.578|
|320|FD|33.895|291.520|
|320|AD|56.027|375.305|

AD increment and absolute peak largest at the largest measured scale. Row blocking changes temporary storage but does not eliminate the O(P^2) dense operator. No steady-state, GPU, or full optimizer memory claim.

## Remaining gates

Full-package CI, direct comparison to the original NumPy full-adjoint directional contraction and production exact-solid-angle operator, near-touching-panel quadrature refinement, analytic ellipsoid reference, full vertex-gradient performance, free-surface/rotation derivatives and GPU/SDAA remain open. No training, shape optimization qualification, engineering prediction or paper-ready claim. Original numerical defaults preserved.
