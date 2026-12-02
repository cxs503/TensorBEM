"""Content-addressed tracing of report artifacts (KPI-TRACE-100).

The KPI ("every terminal mission has a traceable report artifact") is only
auditable if a claim can be *resolved* to bytes and those bytes can be checked
again later.  This module implements the minimal Merkle-style scheme used by
the audit:

* :func:`sha256_file` -- digest of the artifact exactly as stored on disk;
* :func:`manifest_entry` -- one manifest record (path, kind, size, digest,
  owning mission ids);
* :func:`build_manifest` -- canonical (sorted, JSON-stable) manifest with a
  chain head = sha256 over the canonical entry list;
* :func:`verify_manifest` -- re-hash every referenced file and re-derive the
  head, so a single edited byte or a dropped entry is reported, not tolerated.

Design note (lineage): the scheme follows the content-addressed / attestation
lineage (Git object store, in-toto link metadata, SLSA provenance) in the only
part that matters for this KPI -- *identity by digest, verification by
re-computation* -- without importing any of their policy machinery.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

CHUNK = 1 << 20


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Canonical serialisation: stable key order, no whitespace surprises."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def manifest_entry(
    relpath: str,
    *,
    kind: str,
    sha256: str,
    size: int,
    mission_ids: Iterable[int] = (),
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry = {
        "path": relpath.replace("\\", "/"),
        "kind": kind,
        "sha256": sha256,
        "size": int(size),
        "mission_ids": sorted({int(m) for m in mission_ids}),
    }
    if extra:
        entry["extra"] = extra
    return entry


def entry_for_file(root: str | Path, path: str | Path, *, kind: str, mission_ids: Iterable[int] = ()) -> dict[str, Any]:
    root = Path(root)
    path = Path(path)
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    return manifest_entry(
        rel,
        kind=kind,
        sha256=sha256_file(path),
        size=path.stat().st_size,
        mission_ids=mission_ids,
    )


def build_manifest(entries: Iterable[dict[str, Any]], *, scope: str, generated_by: str, notes: str = "") -> dict[str, Any]:
    """Sort entries by path and pin a chain head over their canonical form."""
    items = sorted(entries, key=lambda e: e["path"])
    paths = [e["path"] for e in items]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate manifest path: the same artifact would be counted twice")
    head = sha256_bytes(canonical_json(items).encode("utf-8"))
    return {
        "schema": "trace-manifest/v1",
        "scope": scope,
        "generated_by": generated_by,
        "notes": notes,
        "count": len(items),
        "head": head,
        "entries": items,
    }


def verify_manifest(manifest: dict[str, Any], root: str | Path) -> dict[str, Any]:
    """Recompute every digest and the chain head.

    Returns a report with ``ok`` False as soon as anything moved, shrank or was
    edited; missing files are reported separately from digest mismatches so the
    failure mode stays diagnosable.
    """
    root = Path(root)
    findings: list[dict[str, Any]] = []
    entries = list(manifest.get("entries") or [])
    for entry in entries:
        path = root / entry["path"]
        if not path.is_file():
            findings.append({"path": entry["path"], "problem": "missing"})
            continue
        size = path.stat().st_size
        if size != entry["size"]:
            findings.append({"path": entry["path"], "problem": "size", "expected": entry["size"], "got": size})
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            findings.append({"path": entry["path"], "problem": "digest", "expected": entry["sha256"], "got": digest})
    recomputed_head = sha256_bytes(canonical_json(sorted(entries, key=lambda e: e["path"])).encode("utf-8"))
    head_ok = recomputed_head == manifest.get("head")
    if not head_ok:
        findings.append({"path": "<manifest>", "problem": "head", "expected": manifest.get("head"), "got": recomputed_head})
    if manifest.get("count") != len(entries):
        findings.append({"path": "<manifest>", "problem": "count", "expected": len(entries), "got": manifest.get("count")})
    return {
        "ok": not findings,
        "checked": len(entries),
        "head": recomputed_head,
        "findings": findings,
    }