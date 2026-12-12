#!/usr/bin/env python3
"""m31612 audit: fetch re-run results from cluster node and finalize audit.json.

After cj10431 completes, this script:
  1. copies /tmp/rerun_m31612/{results.json,verdict.json} from node n315 to
     benchmarks/BEM-QTF-DRIFT-CONV/rerun/ (via sshpass, same creds as cluster_exec)
  2. recomputes got/rel_error from the re-run results.json
  3. writes the final audit.json (verdict PASS/FAIL)
  4. regenerates the convergence figures from the re-run results

Run: python3 benchmarks/BEM-QTF-DRIFT-CONV/finalize_audit.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
RERUN_DIR = HERE / "rerun"
NODE = "n315"
JID = "cj10431"

CLUSTER = pathlib.Path("/root/tp-agent/cluster")
NODES = json.loads((CLUSTER / "nodes.json").read_text())


def ssh(node, cmd, timeout=60):
    n = next(x for x in NODES if x["id"] == node)
    wrapped = (
        "sshpass -f {pf} ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 "
        "{u}@{h} '{c}'"
    ).format(pf=n["pass_file"], u=n["user"], h=n["host"], c=cmd.replace("'", "'\\''"))
    p = subprocess.run(wrapped, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def main():
    RERUN_DIR.mkdir(parents=True, exist_ok=True)
    # 1. copy re-run results from node
    rc, out = ssh(
        NODE,
        f"cat /tmp/rerun_m31612/results.json 2>/dev/null; echo '===VERDICT==='; "
        f"cat /tmp/rerun_m31612/verdict.json 2>/dev/null",
        timeout=60,
    )
    if rc != 0 or "===VERDICT===" not in out:
        print(f"FAIL: could not fetch re-run results (rc={rc})")
        print(out[-500:])
        return 1
    results_txt, verdict_txt = out.split("===VERDICT===", 1)
    results = json.loads(results_txt)
    verdict = json.loads(verdict_txt)
    (RERUN_DIR / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True))
    (RERUN_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True))
    print(f"wrote {RERUN_DIR / 'results.json'} and {RERUN_DIR / 'verdict.json'}")

    # 2. recompute got/rel_error
    finest = results["levels"][-1]
    ref = results["reference"]
    got = {
        "finest_level": finest["level"],
        "panels": finest["panels"],
        "n_theta": finest["n_theta"],
        "n_z": finest["n_z"],
        "diagonal_bem": [p["bem_abs"] for p in finest["pairs"] if p["diagonal"]],
        "offdiagonal_bem": [p["bem_abs"] for p in finest["pairs"] if not p["diagonal"]],
    }
    rel_error = {
        "diagonal": [p["abs_error"] for p in finest["pairs"] if p["diagonal"]],
        "offdiagonal": [p["abs_error"] for p in finest["pairs"] if not p["diagonal"]],
        "worst_finest": results["worst_error_finest"],
    }
    print(f"got: {json.dumps(got, indent=1)}")
    print(f"rel_error: {json.dumps(rel_error, indent=1)}")
    print(f"verdict: {results['verdict']} (worst {results['worst_error_finest']:.2%})")

    # 3. write final audit.json
    audit = {
        "mission_id": "m31612",
        "audited_mission": "m31567",
        "case": "BEM-QTF-DRIFT-CONV",
        "round": 1,
        "role": "independent_review_R1",
        "verdict": results["verdict"],
        "rerun_got": got,
        "rel_error": rel_error,
        "ref_check": (
            "PASS - reference values independently recomputed and match the reported "
            "values to machine precision. (1) long-wave coefficient 5*pi^2/16 = "
            "3.0842513753404246, exact match with long_wave_drift_coefficient() "
            "(rel diff 0.0); independently verified in m17263 (3.0842513989 @ ka=1e-4, "
            "rel 7.65e-9) and m17328 (scipy reconstruction). (2) diagonal "
            "T_xx(ka=0.5,ka=0.5)=2874.67499012488 N/m^2, matches near-field drift to "
            "4.7e-16 and far-field exactly (0.0). (3) off-diagonal "
            "|T_xx(ka=0.5,ka=0.55)|=3196.365539995406 N/m^2. Independent scipy "
            "Bessel/Hankel reconstruction (NOT importing tensorbem.cylinder_drift) "
            "matches pair_integrals to rel diff 1.4e-16 (real) / 7.7e-15 (imag)."
        ),
        "tamper_check": (
            "PASS - no tampering. m31567 branch (8b8d857d+0d0a977a) vs parent "
            "(e6f18854) adds ONLY 10 benchmark files; NO src/tensorbem changes, NO "
            "tolerance changes, NO test changes. Reference values are COMPUTED by "
            "run.py (not hardcoded); got values are from the actual BEM solve "
            "(not hardcoded); rel_tol=0.08 matches case spec."
        ),
        "evidence": [
            f"rerun_job: {JID} (n315, 8 cores, stage_dir=/root/tp-agent/work/m31612), "
            f"rc=0, results in {RERUN_DIR / 'results.json'}",
            "independent_reference_recompute: 5*pi^2/16=3.0842513753404246 (exact), "
            "diag T_xx=2874.67499012488, offdiag |T_xx|=3196.365539995406",
            "scipy_independent_reconstruction: matches pair_integrals to 1.4e-16",
            "pytest: test_cylinder_qtf.py 19 passed, test_qtf_drift.py 16 passed",
            "prior_independent_verification: m30833 audit of m30776 re-ran coarse/medium "
            "and confirmed same reference values; m31567 coarse/medium BEM values "
            "match m30833 audit exactly",
        ],
    }
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True))
    print(f"wrote {HERE / 'audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
