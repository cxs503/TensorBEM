"""Figures for the KPI-TRACE-100 audit report (reads ``artifacts/kpi_trace_100/audit.json``).

Numbers are never typed into the plot calls; every bar is read from the audit
JSON produced by ``python -m tools.trace_audit.cli audit``, so a re-run with new
data updates the figures and cannot drift from the report text.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
ART = REPO_ROOT / "artifacts/kpi_trace_100"
FIG = ART / "figures"


def load() -> dict:
    return json.loads((ART / "audit.json").read_text(encoding="utf-8"))


def fig_fleet(audit: dict) -> Path:
    fleet = {k: v for k, v in audit["fleet"].items() if k != "__ALL__"}
    repos = sorted(fleet, key=lambda r: -(fleet[r]["T1_report_coverage_pct"] or 0.0))
    vals = [fleet[r]["T1_report_coverage_pct"] or 0.0 for r in repos]
    n = [fleet[r]["terminal_missions"] for r in repos]
    allv = audit["fleet"]["__ALL__"]["T1_report_coverage_pct"]

    fig, ax = plt.subplots(figsize=(11, 6.0), dpi=150)
    colors = ["#b03030" if r == audit["repo"] else "#4a6fa5" for r in repos]
    bars = ax.bar(range(len(repos)), vals, color=colors)
    ax.axhline(100.0, color="#206020", lw=1.6, ls="--", label="KPI target 100%")
    ax.axhline(allv, color="#666666", lw=1.2, ls=":", label=f"fleet mean {allv:.2f}%")
    for i, (b, v, k) in enumerate(zip(bars, vals, n)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n(n={k})", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(range(len(repos)))
    ax.set_xticklabels(repos, rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("T1: terminal missions with a REAL report artifact [%]")
    ax.set_ylim(0, 118)
    ax.set_title(
        "KPI-TRACE-100 measured coverage per repository\n"
        f"terminal = finished_at IS NOT NULL OR status in (succeeded, failed, revoked, stopped); "
        f"fleet n={audit['fleet']['__ALL__']['terminal_missions']}",
        fontsize=9,
    )
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig1_fleet_T1_coverage.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_levels_and_stage(audit: dict) -> Path:
    primary = audit["definitions"]["either"]
    levels = primary["report_levels"]
    sources = primary["fail_stage_sources"]
    windows = audit["windows"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150)

    ax = axes[0]
    names = ["REAL", "PARTIAL", "MISSING"]
    vals = [levels.get(k, 0) for k in names]
    cols = ["#2f7d32", "#c9a227", "#b03030"]
    bars = ax.bar(names, vals, color=cols)
    total = sum(vals)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v} ({100.0 * v / total:.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"{audit['repo']}: report-artifact level (n={total})", fontsize=9)
    ax.set_ylabel("terminal missions")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    keys = ["column", "result.fail_stage", "headline_only", "none"]
    vals = [sources.get(k, 0) for k in keys]
    bars = ax.bar(range(len(keys)), vals, color=["#2f7d32", "#4a6fa5", "#c9a227", "#b03030"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
    ax.set_title(
        f"fail_stage provenance of failed missions\n(column null but JSON present: {primary['stage_column_null_json_present']})",
        fontsize=9,
    )
    ax.set_ylabel("failed terminal missions")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    order = ["all", "last_30d", "last_7d", "last_24h"]
    labels = ["all", "30 d", "7 d", "24 h"]
    vals = [windows[k]["T1_report_coverage_pct"] or 0.0 for k in order]
    ns = [windows[k]["terminal_missions"] for k in order]
    ax.plot(labels, vals, "o-", color="#4a6fa5")
    for i, (v, k) in enumerate(zip(vals, ns)):
        ax.annotate(f"{v:.2f}%\nn={k}", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
    ax.axhline(100.0, color="#206020", lw=1.4, ls="--")
    ax.set_ylim(0, 118)
    ax.set_title("T1 by trailing window (definition sensitivity of the trend)", fontsize=9)
    ax.set_ylabel("T1 [%]")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out = FIG / "fig2_levels_stage_windows.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_gap_reasons(audit: dict) -> Path:
    primary = audit["definitions"]["either"]
    gaps = primary["gaps"]
    kinds = {}
    for gap in gaps:
        for kind in gap["gap_kinds"]:
            kinds[kind] = kinds.get(kind, 0) + 1
    both = sum(1 for gap in gaps if len(gap["gap_kinds"]) > 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    names = sorted(kinds, key=lambda k: -kinds[k]) + ["both_gaps"]
    vals = [kinds[k] for k in sorted(kinds, key=lambda k: -kinds[k])] + [both]
    bars = ax.bar(range(len(names)), vals, color=["#b03030", "#c9a227", "#7a3b8f"][: len(names)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("terminal missions")
    ax.set_title(f"{audit['repo']}: gap ledger ({len(gaps)} missions, {both} with both defects)", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "fig3_gap_ledger.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> list[Path]:
    audit = load()
    return [fig_fleet(audit), fig_levels_and_stage(audit), fig_gap_reasons(audit)]


if __name__ == "__main__":
    for path in main():
        print(f"wrote {path}")