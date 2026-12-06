#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate final results into results.json and tables.md.

TTFT gain is paired per seed: (w0 - policy) / w0 of the steady-state TTFT p99
(first quarter of arrivals skipped). Positive means the policy is faster.
Summaries give the median across seeds with the min..max range.
"""

import json
import statistics

from common import HERE, POLICIES, WORKLOADS, Case
from experiments import (BANDWIDTHS, LOADS, MODES, SEEDS, SENSITIVITY_LOADS, SENSITIVITY_POLICIES, rate, sat)

MEAN_KEYS = ["transfer_mean", "transfer_p99", "ttft_p50", "ttft_p99", "itl_mean", "itl_p99", "e2e_mean",
             "readmissions", "hit_decode", "busy_candidate", "chose_busy", "overrode_memory", "conflict"]


def load(case: Case) -> dict | None:
    path = case.path / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def cell(workload: str, rate_: float, seeds, policies, **kw) -> dict | None:
    per = {p: [load(Case(workload, rate_, s, p, **kw)) for s in seeds] for p in policies}
    if any(m is None for ms in per.values() for m in ms):
        return None
    out = {"rate": rate_, "seeds": len(seeds), "policies": {}}
    base = [m["ttft_p99"] for m in per["w0"]]
    for p, ms in per.items():
        row = {k: statistics.mean(m[k] for m in ms) for k in MEAN_KEYS if k in ms[0]}
        gains = [(b - m["ttft_p99"]) / b for b, m in zip(base, ms)]
        row["gain_median"], row["gain_min"], row["gain_max"] = statistics.median(gains), min(gains), max(gains)
        out["policies"][p] = row
    return out


def main_grid() -> dict:
    res = {}
    for mode in MODES:
        for w in WORKLOADS:
            for load_ in LOADS:
                c = cell(w, rate(w, load_), SEEDS[load_], POLICIES, mode=mode)
                if c:
                    res[f"{mode}/{w}/{int(load_ * 100)}"] = c
    return res


def bandwidth_grid() -> dict:
    res = {}
    for w in WORKLOADS:
        for bw in BANDWIDTHS + [25.0]:
            for load_ in SENSITIVITY_LOADS:
                c = cell(w, rate(w, load_), SEEDS[load_], SENSITIVITY_POLICIES, bandwidth=bw)
                if c:
                    res[f"{w}/{bw}/{int(load_ * 100)}"] = c
    return res


def topology_grid() -> dict:
    res = {}
    for w in WORKLOADS:
        for topo in ["8P4D", "6P6D", "4P8D"]:
            for load_ in SENSITIVITY_LOADS:
                try:
                    r = rate(w, load_, topo)
                except (KeyError, TypeError):
                    continue
                c = cell(w, r, SEEDS[load_], SENSITIVITY_POLICIES, topology=topo)
                if c:
                    res[f"{w}/{topo}/{int(load_ * 100)}"] = c
    return res


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def gain(row: dict) -> str:
    return f"{pct(row['gain_median'])} ({pct(row['gain_min'])}..{pct(row['gain_max'])})"


def tables(results: dict) -> str:
    out = []
    sats = json.loads((HERE / "saturation.json").read_text())
    out.append("## Saturation rate at w=0, req/s\n\n| Workload | 8P4D | 6P6D | 4P8D |\n|---|---|---|---|")
    for w in WORKLOADS:
        out.append(f"| {w} | " + " | ".join(str(sats.get(f"{w}/{t}", {}).get("saturation_rate", "")) for t in TOPOLOGIES_ORDER) + " |")

    if "headline" in results:
        names = list(POLICIES)
        out.append("\n## Saturation rate per policy, 8P4D, missing-blocks (median of seeds 1-3, req/s)\n")
        out.append("| Workload | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1))
        for w, per in results["headline"].items():
            vals = []
            for p in names:
                s = [v["saturation_rate"] for v in per[p].values() if v["saturation_rate"] is not None]
                vals.append(f"{statistics.median(s):g}" if s else "")
            out.append(f"| {w} | " + " | ".join(vals) + " |")

    for mode in MODES:
        out.append(f"\n## Main grid, 8P4D, 25 GB/s, {mode}\n")
        out.append("| Workload | Load | Rate | Transfer p99 w0 / w4 / none (ms) | TTFT p99 w0 / w4 / none (ms) "
                   "| Gain w1 | Gain w4 | Gain w1000 | ITL w0 / w1000 (ms) | Readm. w0 | Conflict w0 | Overrode w4 |")
        out.append("|" + "---|" * 12)
        for key, c in results["main"].items():
            m, w, load_ = key.split("/")
            if m != mode:
                continue
            P = c["policies"]
            out.append(
                f"| {w} | {load_}% | {c['rate']:g} | {P['w0']['transfer_p99']:.0f} / {P['w4']['transfer_p99']:.0f} / {P['none']['transfer_p99']:.0f} "
                f"| {P['w0']['ttft_p99']:.0f} / {P['w4']['ttft_p99']:.0f} / {P['none']['ttft_p99']:.0f} "
                f"| {gain(P['w1'])} | {gain(P['w4'])} | {gain(P['w1000'])} "
                f"| {P['w0']['itl_mean']:.1f} / {P['w1000']['itl_mean']:.1f} | {P['w0']['readmissions']:.1f} "
                f"| {P['w0']['conflict']:.1%} | {P['w4']['overrode_memory']:.1%} |")

    out.append("\n## NIC bandwidth, missing-blocks, gain of w4 (median, range)\n")
    out.append("| Workload | Load | 12.5 GB/s | 16.7 GB/s | 25 GB/s | 50 GB/s |\n|---|---|---|---|---|---|")
    for w in WORKLOADS:
        for load_ in SENSITIVITY_LOADS:
            row = []
            for bw in [12.5, 16.7, 25.0, 50.0]:
                c = results["bandwidth"].get(f"{w}/{bw}/{int(load_ * 100)}")
                row.append(gain(c["policies"]["w4"]) if c else "")
            out.append(f"| {w} | {int(load_ * 100)}% | " + " | ".join(row) + " |")

    out.append("\n## Topology, missing-blocks, 25 GB/s, gain of w4 (median, range)\n")
    out.append("| Workload | Load | 8P4D | 6P6D | 4P8D |\n|---|---|---|---|---|")
    for w in WORKLOADS:
        for load_ in SENSITIVITY_LOADS:
            row = []
            for t in TOPOLOGIES_ORDER:
                c = results["topology"].get(f"{w}/{t}/{int(load_ * 100)}")
                row.append(gain(c["policies"]["w4"]) if c else "")
            out.append(f"| {w} | {int(load_ * 100)}% | " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


TOPOLOGIES_ORDER = ["8P4D", "6P6D", "4P8D"]


def main() -> None:
    results = {"main": main_grid(), "bandwidth": bandwidth_grid(), "topology": topology_grid()}
    if (HERE / "headline.json").exists():
        results["headline"] = json.loads((HERE / "headline.json").read_text())
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (HERE / "tables.md").write_text(tables(results))
    print((HERE / "tables.md").read_text())


if __name__ == "__main__":
    main()
