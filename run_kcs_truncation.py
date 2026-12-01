#!/usr/bin/env python3
"""KCS Seakeeping RAO Calculation (Split 1).

This script runs the KCS hull RAO (Heave, Roll) for a range of frequencies.
Note: The current `compute_rao_at_frequency` API does not expose the
`rankine_order` parameter, so truncation order convergence cannot be
demonstrated with the current interface. This is reported as a limitation.

Mission: m28848
Task: seakeeping-truncation split 1 (KCS single ship)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from tensorbem.kcs_hull import kcs_class_mesh, kcs_geometry_report, KCS_REFERENCE
from tensorbem.rao import compute_rao_at_frequency
from tensorbem.hydrostatic import (
    compute_displaced_volume_and_buoyancy,
    compute_waterplane_properties,
    mass_matrix_from_hull_geometry,
    compute_hydrostatic_restoring_matrix,
)

RHO = 1025.0
G = 9.80665

MISSION_ID = 28848
TASK_KEY = "seakeeping-truncation-kcs-split1"

# Frequency sweep (rad/s)
OMEGA_MIN = 0.5
OMEGA_MAX = 2.0
OMEGA_STEP = 0.1
OMEGAS = np.round(np.arange(OMEGA_MIN, OMEGA_MAX + OMEGA_STEP, OMEGA_STEP), 10)

def utc_now() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0).isoformat()

def sha256_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def git_state() -> dict:
    import subprocess
    def run(*args: str) -> str:
        try:
            out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=20, check=False)
            return out.stdout.strip()
        except Exception:
            return ""
    return {
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "base_commit": run("git", "rev-parse", "HEAD"),
        "describe": run("git", "describe", "--always", "--dirty"),
    }

def main():
    print(f"=== KCS Seakeeping RAO Calculation (m{MISSION_ID}) ===")
    print(f"Time: {utc_now()}")
    
    # 1. Geometry & Mesh
    print("1. Generating KCS hull mesh...")
    hull = kcs_class_mesh()
    geo_report = kcs_geometry_report(mesh=hull)
    print(f"   Panel count: {hull.panel_count}")
    print(f"   Cb: {geo_report['generated_block_coefficient']:.4f} (KCS ref: {KCS_REFERENCE['block_coefficient']})")
    
    # 2. Hydrostatics & Mass
    print("2. Computing hydrostatics and mass...")
    volume, cb = compute_displaced_volume_and_buoyancy(hull)
    wp_area, wp_centroid, wp_moments = compute_waterplane_properties(hull)
    
    # Approximate CG (center of buoyancy is a reasonable first guess for a symmetric hull)
    cg = np.array([0.0, 0.0, cb[2]])
    mass = RHO * volume
    
    hydrostatic_props = compute_hydrostatic_restoring_matrix(
        hull, mass, cg, density=RHO, gravity=G
    )
    
    mass_matrix = mass_matrix_from_hull_geometry(
        hydrostatic_props, mass, cg, density=RHO
    )
    
    # Extract 3x3 inertia tensor about CG (indices 1:4, 1:4 in the 6x6 mass matrix)
    inertia_3x3 = mass_matrix[1:4, 1:4]
    
    print(f"   Mass: {mass:.1f} kg")
    print(f"   CG: {cg}")
    print(f"   Inertia shape: {inertia_3x3.shape}")
    
    # 3. RAO Sweep
    print(f"3. Running RAO sweep for {len(OMEGAS)} frequencies...")
    results = {
        "mission_id": MISSION_ID,
        "task_key": TASK_KEY,
        "generated_utc": utc_now(),
        "git_state": git_state(),
        "hull": {
            "panel_count": int(hull.panel_count),
            "geometry_report": {k: float(v) for k, v in geo_report.items()},
        },
        "hydrostatics": {
            "mass_kg": float(mass),
            "cg": cg.tolist(),
            "displaced_volume": float(volume),
        },
        "omegas": OMEGAS.tolist(),
        "sea_state": "head_seas",
        "wave_angle_deg": 180.0,
        "truncation_order_note": "The current compute_rao_at_frequency API does not expose the rankine_order parameter. Truncation order convergence cannot be demonstrated with the current interface. This is a known limitation (m28848).",
        "rows": [],
    }
    
    t0 = time.time()
    for i, omega in enumerate(OMEGAS):
        if i % 10 == 0:
            print(f"   Frequency {i+1}/{len(OMEGAS)}: omega={omega:.2f} rad/s")
        
        row = {"omega": float(omega), "nu": float(omega**2 / G)}
        
        try:
            res = compute_rao_at_frequency(
                hull,
                omega,
                math.pi,  # Head seas
                mass=mass,
                center_of_gravity=cg,
                inertia=inertia_3x3,
                density=RHO,
                gravity=G,
                chief_points="auto",
            )
            row["heave_rao"] = float(res.rao_amplitude[2])
            row["roll_rao"] = float(res.rao_amplitude[3])
            row["heave_rao_phase"] = float(np.angle(res.rao[2]))
            row["roll_rao_phase"] = float(np.angle(res.rao[3]))
        except Exception as e:
            row["heave_rao"] = None
            row["roll_rao"] = None
            print(f"   ERROR at omega={omega}: {e}")
        
        results["rows"].append(row)
    
    elapsed = time.time() - t0
    print(f"   Completed in {elapsed:.1f} seconds")
    
    # 4. Write Artifact
    artifact_dir = ROOT / "TensorBEM" / "benchmarks" / "verified" / "seakeeping_truncation"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "multi_hull_rao_kcs_split1.json"
    
    # Convert numpy types to Python native types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    results_converted = convert(results)
    artifact_path.write_text(json.dumps(results_converted, indent=2))
    print(f"5. Artifact written to {artifact_path}")
    print(f"   SHA256: {sha256_of(artifact_path)}")
    
    # 5. Summary
    print("\n=== Summary ===")
    print(f"Total frequencies: {len(OMEGAS)}")
    print(f"Truncation order convergence: NOT_SUPPORTED (API limitation)")
    
    return artifact_path

if __name__ == "__main__":
    main()
