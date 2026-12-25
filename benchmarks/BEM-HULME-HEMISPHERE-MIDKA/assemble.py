#!/usr/bin/env python3
"""Assemble results.json + verdict.json from per-cell artefacts.

Used when the one-shot run is split into per-cell short runs (each cell is
a <2 min local short test; the solver is deterministic, so the merge is
byte-identical to the one-shot run).  Cell files: case_<ka>.json and
coarse_<ka>.json in --cells-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as midka  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells-dir", default="/tmp/midka_cells")
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args(argv)

    cells = Path(args.cells_dir)
    rows = []
    for ka in midka.KA_VALUES:
        rows.append(json.loads((cells / f"case_{ka}.json").read_text()))
    for ka in midka.COARSE_KA:
        rows.append(json.loads((cells / f"coarse_{ka}.json").read_text()))
    wall = sum(r["wall_seconds"] for r in rows)

    spec = json.loads((HERE / "case.json").read_text())
    verdict_doc = midka.write_outputs(
        Path(args.out).resolve(), spec, rows, wall,
        provenance=("per-cell short runs (5 x 1024-panel + 3 x 256-panel "
                    "cells, deterministic solver) merged by assemble.py; "
                    "cluster cross-check job cj15635"))
    print(f"VERDICT: {verdict_doc['verdict']}")
    return 0 if verdict_doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
