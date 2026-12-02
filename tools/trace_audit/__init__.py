"""KPI-TRACE-100 audit toolkit: terminal mission -> traceable report artifact.

Entry points (``python -m tools.trace_audit.cli <cmd>``):

``audit``  measure T1 (report-artifact coverage) / T2 (terminal-state stage
           completeness) for one repo or the whole fleet, under every named
           terminal-state definition, plus windowed sensitivity and the gap
           ledger;
``stub``   write one hash-pinned trace stub per terminal mission and a
           content-addressed manifest over them (honest closure of the ledger,
           never counted as KPI coverage);
``verify`` re-hash a manifest and fail loudly on any drift.

See ``docs/dev_report_m18936_kpi_trace_100.md`` for the measured numbers and the
method lineage.
"""
from .coverage import TERMINAL_DEFS, coverage, report_level, resolve_stage
from .manifest import build_manifest, entry_for_file, sha256_file, verify_manifest

__all__ = [
    "TERMINAL_DEFS",
    "build_manifest",
    "coverage",
    "entry_for_file",
    "report_level",
    "resolve_stage",
    "sha256_file",
    "verify_manifest",
]