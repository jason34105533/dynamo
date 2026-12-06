#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Figure for the final report: TTFT p99 gain of w=4 over w=0.

Top row: gain versus load at 25 GB/s. Bottom row: gain versus NIC bandwidth at
70% load. Columns are the cache-hit levels; lines are output lengths. Markers
are the median across seeds and bars the min..max range, clipped to the axes.

Run: uv run --no-project --with matplotlib python3 figures.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE

POLICY = "w4"
HITS = [("h0", "No prefix sharing"), ("h50", "50% shared prefix"), ("h90", "90% shared prefix")]
OUTPUTS = [("short", "64 tokens", "#257de0", "o"), ("medium", "400 tokens", "#f47230", "s"),
           ("mixed", "Mixed 64/2000", "#00b894", "^")]
LOADS = [30, 50, 70, 90]
BANDWIDTHS = [12.5, 16.7, 25.0, 50.0]
YLIM = (-20, 50)
TEXT, GRID = "#191919", "#e5e5e5"


def series(results: dict, keys: list[str]) -> tuple[list[float], list[float], list[float]]:
    rows = [results[k]["policies"][POLICY] for k in keys]
    return ([100 * r["gain_median"] for r in rows], [100 * r["gain_min"] for r in rows],
            [100 * r["gain_max"] for r in rows])


def panel(ax, xs, data, offsets):
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    for (name, label, color, marker), dx in zip(OUTPUTS, offsets):
        med, lo, hi = data[name]
        x = [i + dx for i in range(len(xs))]
        lo_c = [max(v, YLIM[0]) for v in lo]
        hi_c = [min(v, YLIM[1]) for v in hi]
        ax.errorbar(x, med, yerr=[[m - l for m, l in zip(med, lo_c)], [h - m for m, h in zip(med, hi_c)]],
                    color=color, marker=marker, ms=4, lw=1.5, elinewidth=0.8, capsize=0, label=label, zorder=3)
    ax.set_xticks(range(len(xs)))
    ax.set_ylim(*YLIM)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=TEXT, length=2)


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 8, "text.color": TEXT,
                         "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharey=True)
    offsets = [-0.08, 0.0, 0.08]
    for col, (hit, title) in enumerate(HITS):
        load_data = {o: series(results["main"], [f"destination_missing/{hit}-{o}/{l}" for l in LOADS])
                     for o, *_ in OUTPUTS}
        panel(axes[0][col], LOADS, load_data, offsets)
        axes[0][col].set_xticklabels([f"{l}%" for l in LOADS])
        axes[0][col].set_title(title, fontsize=8.5)
        axes[0][col].set_xlabel("Load (share of saturation rate), 25 GB/s")
        bw_data = {o: series(results["bandwidth"], [f"{hit}-{o}/{bw}/70" for bw in BANDWIDTHS]) for o, *_ in OUTPUTS}
        panel(axes[1][col], BANDWIDTHS, bw_data, offsets)
        axes[1][col].set_xticklabels([f"{bw:g}" for bw in BANDWIDTHS])
        axes[1][col].set_xlabel("NIC bandwidth (GB/s), 70% load")
    for row in axes:
        row[0].set_ylabel("TTFT p99 gain (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               title="Output length", title_fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.2)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "gain.pdf")
    fig.savefig(out / "gain.png", dpi=200)
    print(out / "gain.pdf")


if __name__ == "__main__":
    main()
