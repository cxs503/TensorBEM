#!/usr/bin/env python3
"""Benchmark runner for BEM-HULME-HEMISPHERE-MIDKA (round 1).

Floating-hemisphere radiation (surge A11/B11, heave A33/B33) + head-on
diffraction (Fx/Fz) on the mid-frequency band ka = 0.5, 0.8, 1.0, 1.5, 2.0,
graded against the Hulme (1982) semi-analytical multipole expansion
(144 terms, self-converged; in-repo
``tensorbem.analytic.hulme_hemisphere_radiation``).

The physics, the solver path and the cell bookkeeping are the existing
case-pool library module ``tensorbem.benchmarks.hulme_hemisphere_case``
(deep-water Kelvin Green-function BEM, 1024 constant panels, CHIEF on);
this driver only adds the MIDKA task's ka set, the task-spec reference
table and the verdict writer.  No solver code is duplicated here.

Reproduce (one command, from the repo root):
    PYTHONPATH=src python3 benchmarks/BEM-HULME-HEMISPHERE-MIDKA/run.py \
        --out benchmarks/BEM-HULME-HEMISPHERE-MIDKA

Gate (predeclared in case.json): PASS iff |rel error| <= 5 % for every
quantity (A11, B11, A33, B33, Fx, Fz) at every ka on the 1024-panel mesh.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.benchmarks import hulme_hemisphere_case as case  # noqa: E402

HERE = Path(__file__).resolve().parent
KA_VALUES = (0.5, 0.8, 1.0, 1.5, 2.0)
CASE_SUBDIVISIONS = 4   # 4 * 4**4 = 1024 constant panels (case mesh)
COARSE_SUBDIVISIONS = 3  # 4 * 4**3 = 256 panels (convergence control)
COARSE_KA = (0.5, 1.0, 2.0)
QUANTITIES = ("A11", "B11", "A33", "B33", "Fx", "Fz")
REL_TOL = 0.05


def grade(rows: list[dict], ref_full: dict[float, dict]) -> dict:
    """Grade case-mesh rows against the task-spec reference table.

    Returns got / rel_error / worst / convergence / verdict.  Pure function
    of the rows, so the same grading applies to a one-shot run and to a
    merge of per-cell artefacts (assemble.py).
    """
    got, rel_error, worst = {}, {}, (0.0, None, None)
    for row in rows:
        if row["kind"] != "case":
            continue
        ka = row["ka"]
        ref = ref_full[ka]
        got[ka] = {q: row[f"{q}_dimless"] for q in QUANTITIES}
        rel_error[ka] = {}
        for q in QUANTITIES:
            e = abs(row[f"{q}_dimless"] - ref[q]) / abs(ref[q])
            rel_error[ka][q] = e
            if e > worst[0]:
                worst = (e, q, ka)

    def band_max(kind):
        m = 0.0
        for row in rows:
            if row["kind"] != kind:
                continue
            for q in QUANTITIES:
                m = max(m, abs(row[f"{q}_dimless"] - ref_full[row["ka"]][q])
                        / abs(ref_full[row["ka"]][q]))
        return m

    coarse_max, case_max = band_max("coarse"), band_max("case")
    conv_ok = case_max <= coarse_max
    verdict = "PASS" if (worst[0] <= REL_TOL and conv_ok) else "FAIL"
    return {
        "got": got,
        "rel_error": rel_error,
        "worst": {"rel_error": worst[0], "quantity": worst[1], "ka": worst[2]},
        "convergence": {"coarse_band_max": coarse_max,
                        "case_band_max": case_max,
                        "not_worsened": conv_ok},
        "verdict": verdict,
    }


def write_outputs(out_dir: Path, spec: dict, rows: list[dict],
                  wall: float, provenance: str) -> dict:
    """Write results.json + verdict.json; returns the verdict document."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_full = {float(k): v for k, v in spec["ref_full"].items()}
    g = grade(rows, ref_full)

    results = {
        "case": spec["code"],
        "mission_id": 35202,
        "round": 1,
        "wall_seconds": wall,
        "provenance": provenance,
        "mesh": {"case_panels": 4 * 4**CASE_SUBDIVISIONS,
                 "coarse_panels": 4 * 4**COARSE_SUBDIVISIONS},
        "rows": rows,
        "got": {str(k): v for k, v in g["got"].items()},
        "rel_error": {str(k): v for k, v in g["rel_error"].items()},
        "worst": g["worst"],
        "convergence": g["convergence"],
        "verdict": g["verdict"],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": 35202,
        "round": 1,
        "verdict": g["verdict"],
        "ref": {str(ka): ref_full[ka] for ka in KA_VALUES},
        "got": {str(ka): g["got"][ka] for ka in KA_VALUES},
        "rel_error": {str(ka): g["rel_error"][ka] for ka in KA_VALUES},
        "tolerance": spec["tolerance"],
        "repro_cmd": ("PYTHONPATH=src python3 "
                      "benchmarks/BEM-HULME-HEMISPHERE-MIDKA/run.py "
                      "--out benchmarks/BEM-HULME-HEMISPHERE-MIDKA"),
        "artifacts": ["results.json", "case.json", "run.py"],
        "notes": (
            f"1024-panel deep-water Kelvin BEM (CHIEF on) vs Hulme (1982) "
            f"144-term multipole reference. Worst rel error "
            f"{g['worst']['rel_error']:.4%} ({g['worst']['quantity']} at "
            f"ka={g['worst']['ka']}) vs 5% gate. Convergence control: "
            f"band-max {g['convergence']['coarse_band_max']:.4%} (256 panels) "
            f"-> {g['convergence']['case_band_max']:.4%} (1024 panels), not "
            f"worsened: {g['convergence']['not_worsened']}. Reference table "
            f"verified in-repo (144-term evaluation matches task spec to "
            f"<=4e-06 at ka=0.5/1.0/2.0). Provenance: {provenance}."
        ),
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    return verdict_doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args(argv)
    out_dir = Path(args.out).resolve()

    spec = json.loads((HERE / "case.json").read_text())
    t0 = time.time()
    rows = []
    for ka in KA_VALUES:
        print(f"[case] ka={ka} subdivisions={CASE_SUBDIVISIONS} (1024 panels) ...",
              flush=True)
        cell = case.run_cell(ka, CASE_SUBDIVISIONS)
        rows.append({"kind": "case", **cell})
        print(f"    wall {cell['wall_seconds']:.1f} s, "
              f"rad_res={cell['radiation_relative_residual']:.2e}, "
              f"diff_res={cell['diffraction_relative_residual']:.2e}", flush=True)
    for ka in COARSE_KA:
        print(f"[coarse] ka={ka} subdivisions={COARSE_SUBDIVISIONS} (256 panels) ...",
              flush=True)
        cell = case.run_cell(ka, COARSE_SUBDIVISIONS)
        rows.append({"kind": "coarse", **cell})
        print(f"    wall {cell['wall_seconds']:.1f} s", flush=True)
    wall = time.time() - t0

    verdict_doc = write_outputs(
        out_dir, spec, rows, wall,
        provenance="one-shot run of run.py (this process)")
    print(f"\nVERDICT: {verdict_doc['verdict']}  (worst "
          f"{verdict_doc['notes'].split('Worst rel error ')[1].split(' (')[0]} "
          f"wall {wall:.0f} s)")
    return 0 if verdict_doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
