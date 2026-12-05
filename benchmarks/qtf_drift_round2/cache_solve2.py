"""Populate the diffraction cache for one (n_theta, n_z, ka) triple.

Usage: python3 benchmarks/qtf_drift_round2/cache_solve2.py <n_theta> <n_z> <ka> [--tag T]
Each invocation solves ONE diffraction problem and writes it to the cache.
"""
import argparse, importlib.util, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("qtf_run", ROOT / "benchmarks/qtf_drift_round2/run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_theta", type=int)
    ap.add_argument("n_z", type=int)
    ap.add_argument("ka", type=float)
    ap.add_argument("--cache", default="artifacts/qtf_drift_round2/cache")
    ap.add_argument("--tag", default="custom")
    args = ap.parse_args()
    depth = float(run.DEPTH_FACTOR) / args.ka
    mesh = run.bottom_mounted_cylinder_mesh(1.0, depth, n_theta=args.n_theta, n_z=args.n_z)
    res = run._diffraction(mesh, args.ka, cache=args.cache, tag=f"{args.tag}")
    print(f"cached ({args.n_theta},{args.n_z}) ka={args.ka} panels={mesh.panel_count} residual={res.relative_residual:.2e}")

if __name__ == "__main__":
    main()
