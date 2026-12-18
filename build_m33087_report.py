#!/usr/bin/env python3
"""Build and post the m33087 independent-review report (BEM-SPHERE-IRREGULAR-KA-CHIEF)."""
import base64, json, os, sys, requests

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

def token():
    r = requests.post(f"{BASE}/auth/login", json={"username": USER, "password": PASS}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]

def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

fig_dir = "benchmarks/BEM-SPHERE-IRREGULAR-KA-CHIEF"
figures = [
    {"name": "fig01_cross_section_comparison.png",
     "caption": "Scattering cross-section sigma (m^2) at ka=pi: Mie reference vs CHIEF-augmented BEM vs unaugmented control, 320 and 1280 panels.",
     "png_base64": b64(f"{fig_dir}/fig01_cross_section_comparison.png")},
    {"name": "fig02_directivity.png",
     "caption": "Far-field directivity |f(d)|^2 of the CHIEF-augmented BEM solution at ka=pi (1280 panels) vs Mie series.",
     "png_base64": b64(f"{fig_dir}/fig02_directivity.png")},
    {"name": "fig03_convergence.png",
     "caption": "Relative error vs panel count: CHIEF-augmented error converges (1.25% -> 0.33%), unaugmented control error is mesh-independent (~8-9%), the signature of the irregular-frequency non-uniqueness.",
     "png_base64": b64(f"{fig_dir}/fig03_convergence.png")},
]

markdown = """# Independent Review R1: BEM-SPHERE-IRREGULAR-KA-CHIEF (m33080 -> m33087)

## 1. Problem and reference provenance
Rigid-sphere plane-wave scattering **exactly at the first irregular wavenumber ka=pi** (radius a=1 m, k=pi rad/m). At ka=pi the exterior Neumann boundary-integral operator loses uniqueness because the interior Dirichlet problem has eigenvalue j_0(pi)=0; the unaugmented BEM therefore returns a wrong, mesh-independent cross-section, and CHIEF (Schenck 1968 / Jones 1974) interior null-field rows must restore the Mie-series solution.

**Reference (independent verification):** Mie series sigma = (4*pi/k^2) sum_n (2n+1)|A_n|^2, A_n = -j_n'(ka)/h_n^(1)'(ka). Independent recomputation with scipy spherical_jn/spherical_yn (n_terms=19) gives **sigma = 3.3356031203423817 m^2**, sigma/(pi a^2) = 1.0617554495904806 — matches the in-repo reference 3.33560312 to 1e-10. Irregular wavenumber confirmed: j_0(pi) = 3.898e-17 ~ 0; sphere_mode_wavenumbers(1.0,5) = [3.14159265, 4.49340946, 5.7634592, 6.28318531, 7.72525184] matches the spec. In-repo independent source: docs/acoustic3d_helmholtz.md (Mie formula + irregular frequencies ka=pi, 4.4934, 5.7635).

## 2. Method and implementation
- Mesh: icosphere (subdivisions 2 -> 320 panels, 3 -> 1280 panels; surface area 12.33/12.51 vs 4*pi=12.566).
- BEM: exterior Neumann solve (1/2 I - D_k) phi = -S_k q, q_s = -i k (d.n) exp(i k d.y) for a rigid scatterer; CHIEF rows from interior null-field identity; overdetermined system via guarded least squares (lstsq, residual guard 1e-6).
- Cross-section: sigma = int |f(d)|^2 dOmega from the far-field pattern, Gauss-Legendre n_theta=24 x n_phi=48.
- Control: chief_points empty (n_chief=0); CHIEF: n_chief=5 auto-generated interior points.
- Independent rerun: `PYTHONPATH=src python3 benchmarks/BEM-SPHERE-IRREGULAR-KA-CHIEF/run.py --a 1.0 --ka 3.141592653589793 --subdivisions 2 3 --n-chief 5 --json /tmp/rerun_results_m33087.json` (config unchanged from m33080).

## 3. Parameter table
| Parameter | Value |
|---|---|
| radius a | 1.0 m |
| ka | 3.141592653589793 |
| wavenumber k | pi rad/m |
| incident direction | [1,0,0] |
| n_chief | 5 |
| subdivisions | 2, 3 |
| panels | 320, 1280 |
| far-field quadrature | n_theta=24, n_phi=48 |
| tolerance (CHIEF) | rel <= 0.02 |
| tolerance (control fail) | rel > 0.05 |

## 4. Results: reference vs got
| Mesh | Run | sigma (m^2) | rel error | vs 2%/5% |
|---|---|---|---|---|
| 320 | control (no CHIEF) | 3.03991331 | 8.865% | FAIL (>5%) ✓ expected |
| 320 | CHIEF (n=5) | 3.29394833 | 1.249% | PASS (<=2%) |
| 1280 | control (no CHIEF) | 3.06502166 | 8.112% | FAIL (>5%) ✓ expected |
| 1280 | CHIEF (n=5) | 3.32455095 | 0.331% | PASS (<=2%) |
| — | Mie reference | 3.33560312 | — | — |

Independent rerun reproduced every value **bit-for-bit** (all 8 sigma/rel_error fields match to <1e-12), confirming results.json is a genuine run artifact.

## 5. Convergence / sensitivity (at least two points)
1. **CHIEF convergence:** error drops 1.249% -> 0.331% (3.8x) when panels go 320 -> 1280 (h -> h/2), consistent with second-order panel discretisation.
2. **Control mesh-independence:** error stays 8.86% -> 8.11% across the same refinement — the non-uniqueness error is NOT reduced by mesh refinement, the defining signature of sitting on the irregular frequency.
3. **Reference robustness:** Mie sigma is insensitive to n_terms (19 terms, |A_n| decays); independent recomputation agrees to 1e-10.

## 6. Error judgement
- CHIEF 1280-panel: |sigma_BEM/sigma_Mie - 1| = **0.0033 < 3%** (and < 2% tolerance) — PASS.
- Control 1280-panel: 0.0811 > 5% failure floor — PASS (test provably sits on the irregular frequency).
- All reference values verified against an independent computation and an independent in-repo document; no tampering found (branch adds only 8 benchmark files, no source/ref/tolerance edits).

## Verdict: **PASS** (m33080 claim independently reproduced and confirmed)
"""

report = {
    "title": "Independent Review R1: BEM-SPHERE-IRREGULAR-KA-CHIEF — CHIEF vs Mie at ka=pi (m33080 PASS reproduced)",
    "summary": "Independent rerun of m33080 confirms PASS: CHIEF-augmented BEM recovers the Mie rigid-sphere scattering cross-section at the first irregular wavenumber ka=pi to 0.33% (1280 panels, <=2% tolerance) while the unaugmented control fails by 8.11% (>5% floor). Reference verified by independent Mie recomputation (1e-10) and in-repo docs; no tampering; rerun bit-identical.",
    "scenario_key": "BENCH-BEM-SPHERE-IRREGULAR-KA-CHIEF",
    "mission_id": "33087",
    "tags": ["benchmark", "independent-review", "TensorBEM", "CHIEF", "irregular-frequency", "Mie"],
    "markdown": markdown,
    "figures": figures,
}

with open("/tmp/report_m33087.json", "w") as f:
    json.dump(report, f)

tok = token()
r = requests.post(f"{BASE}/tensor/reports", headers={"Authorization": f"Bearer {tok}"},
                  json=report, timeout=120)
print("status:", r.status_code)
try:
    print(r.json())
except Exception:
    print(r.text[:2000])
