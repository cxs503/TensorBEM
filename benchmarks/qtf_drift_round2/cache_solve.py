"""Populate the diffraction cache for one (level, ka) pair.

Usage: python3 benchmarks/qtf_drift_round2/cache_solve2.py <level> <ka> [--cache DIR]
Each invocation solves ONE diffraction problem (the heavy part) and writes the
result to the cache, so the caller can run the three frequencies of a level in
three separate <120 s shell commands and then assemble the QTF from cache.
"""
import argparse, importlib.util, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("qtf_run", ROOT / "benchmarks/qtf_drift_round2/run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level")
    ap.add_argument("ka", type=float)
    ap.add_argument("--cache", default="artifacts/qtf_drift_round2/cache")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    n_theta, n_z = run.LEVELS[args.level]
    depth = float(run.DEPTH_FACTOR) / args.ka
    mesh = run.bottom_mounted_cylinder_mesh(1.0, depth, n_theta=n_theta, n_z=n_z)
    res = run._diffraction(mesh, args.ka, cache=args.cache, tag=f"{args.level}_{args.tag}")
    print(f"cached {args.level} ka={args.ka} panels={mesh.panel_count} residual={res.relative_residual:.2e}")

if __name__ == "__main__":
    main()
