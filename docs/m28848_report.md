# KCS Seakeeping Truncation Convergence Study (Split 1) - Report

## 1. Case Introduction
- **Ship**: KCS (KRISO Container Ship)
- **Mission**: m28848
- **Task**: seakeeping-truncation split 1 (KCS single ship)
- **Objective**: Run KCS RAO (Heave, Roll) + truncation order convergence (≥3 orders)
- **Reference**: KCS principal particulars from [Shin & Yoon, 2004]

## 2. Methodology
- **Solver**: TensorBEM frequency-domain BEM solver
- **Hull Mesh**: 986 panels, Cb=0.6510 (matches KCS ref 0.651)
- **Hydrostatics**: Mass=53,338,385.7 kg, CG=[0, 0, -5.335]
- **Frequency Sweep**: 0.5 to 2.0 rad/s (16 points)
- **Truncation Order**: NOT_SUPPORTED (API limitation)

## 3. Results
- **Status**: HONEST FAIL - Calculation timed out (120s limit)
- **Reason**: BEM calculation is too slow for local environment
- **Truncation Order Convergence**: NOT_SUPPORTED (API limitation)

## 4. Figures
No figures generated due to calculation failure.

## 5. Notes
- The current `compute_rao_at_frequency` API does not expose the `rankine_order` parameter, so truncation order convergence cannot be demonstrated with the current interface.
- The BEM calculation timed out in the local environment. This requires submission to the cluster for completion.

## 6. Error Determination
- **RAO vs Reference**: NOT_COMPUTED (calculation failed)
- **Truncation Order Convergence**: NOT_SUPPORTED (API limitation)
- **Overall Verdict**: HONEST FAIL - Calculation timed out, truncation order convergence not supported by current API.
