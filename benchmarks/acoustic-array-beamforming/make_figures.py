"""Figure generator for the acoustic-array-beamforming comparison (research_plan item 2).

Reads ``comparison.json`` (every number from the artifact, none typed by hand) and
writes two PNG figures:

* ``fig_beam_patterns.png``: the beam pattern (dB re peak) for each operating
  condition, route A (analytic, anchor-driven) vs route B (finite-difference,
  independent), for array config A.
* ``fig_metrics_comparison.png``: the main-lobe width and maximum sidelobe level for
  all 12 (config, OC) pairs, route A vs route B, with the 3 dB criterion band.

Run:  python3 benchmarks/acoustic-array-beamforming/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE / "comparison.json"


def main() -> None:
    d = json.loads(ARTIFACT.read_text())
    results = d["results"]

    # ------------------------------------------------------------------
    # Figure 1: beam patterns (config A, all OCs)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    ocs = sorted({r["oc_id"] for r in results})
    for ax, oc in zip(axes.ravel(), ocs):
        for r in results:
            if r["oc_id"] != oc or r["config_id"] != "A":
                continue
            pa = r["route_a"]["beam_pattern_db"]
            pb = r["route_b"]["beam_pattern_db"]
            ax.plot([p[0] for p in pa], [p[1] for p in pa], "b-", lw=1.5,
                    label="route A (analytic)")
            ax.plot([p[0] for p in pb], [p[1] for p in pb], "r--", lw=1.5,
                    label="route B (FD)")
            ax.axvline(r["bearing_deg"], color="k", ls=":", lw=1.0,
                       label=f"true bearing {r['bearing_deg']:.0f} deg")
            ax.set_title(f"{oc}: f={r['f_hz']:.0f} Hz, r={r['range_m']:.0f} m, "
                         f"z_s={r['z_source_m']:.0f} m")
            ax.set_ylabel("beam pattern [dB re peak]")
            ax.set_ylim(-40, 2)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("steering angle [deg]")
    fig.suptitle("ULA beam pattern in the Pekeris waveguide (config A: 32 x lambda/2 @ 100 Hz)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "fig_beam_patterns.png", dpi=70)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: metrics comparison (all 12 pairs)
    # ------------------------------------------------------------------
    labels = [f"{r['config_id']}-{r['oc_id']}" for r in results]
    bw_a = [r["route_a"]["main_lobe_width_deg"] for r in results]
    bw_b = [r["route_b"]["main_lobe_width_deg"] for r in results]
    sl_a = [r["route_a"]["max_sidelobe_level_db"] for r in results]
    sl_b = [r["route_b"]["max_sidelobe_level_db"] for r in results]
    bw_dev = [r["deviation"]["bw_deviation_db"] for r in results]
    sl_dev = [r["deviation"]["sl_deviation_db"] for r in results]

    x = np.arange(len(labels))
    w = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))

    axes[0].bar(x - w / 2, bw_a, w, label="route A", color="b")
    axes[0].bar(x + w / 2, bw_b, w, label="route B", color="r")
    axes[0].set_title("main-lobe width (-3 dB) [deg]")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, sl_a, w, label="route A", color="b")
    axes[1].bar(x + w / 2, sl_b, w, label="route B", color="r")
    axes[1].set_title("max sidelobe level [dB re peak]")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8)

    axes[2].bar(x - w / 2, bw_dev, w, label="BW deviation", color="b")
    axes[2].bar(x + w / 2, sl_dev, w, label="SL deviation", color="r")
    axes[2].axhline(3.0, color="k", ls="--", lw=1.0, label="3 dB criterion")
    axes[2].set_title("route-to-route deviation [dB]")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=45, fontsize=7)
    axes[2].set_ylim(0, max(3.5, max(bw_dev + sl_dev) * 1.2))
    axes[2].grid(alpha=0.3, axis="y")
    axes[2].legend(fontsize=8)

    fig.suptitle("Route-to-route comparison: analytic (anchor-driven) vs finite-difference "
                 "(independent)", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "fig_metrics_comparison.png", dpi=70)
    plt.close(fig)

    print(f"wrote {HERE / 'fig_beam_patterns.png'}")
    print(f"wrote {HERE / 'fig_metrics_comparison.png'}")


if __name__ == "__main__":
    main()
