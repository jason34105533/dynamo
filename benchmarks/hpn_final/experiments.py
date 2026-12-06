#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Final experiments. Stages run in order and skip cases that already ran.

  saturation  w=0 saturation rate per workload and topology (seed 1)
  main        8P4D, 25 GB/s: hit x output x load x policy x transfer mode
  headline    saturation rate of each policy (seeds 1-3)
  bandwidth   12.5 / 16.7 / 50 GB/s, w0 / w4 / none, missing-blocks mode
  topology    6P6D and 4P8D, w0 / w4 / none, missing-blocks mode

Usage: experiments.py [stage ...]   (default: all stages)
"""

import json
import sys
import time

from common import HERE, POLICIES, WORKLOADS, Case, is_stable, run_all, saturation_rate

COARSE = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
LOADS = [0.3, 0.5, 0.7, 0.9]
SEEDS = {0.3: range(1, 6), 0.5: range(1, 6), 0.7: range(1, 6), 0.9: range(1, 11)}
MODES = ["destination_missing", "full_prompt"]
SENSITIVITY_POLICIES = ["none", "w0", "w4"]
SENSITIVITY_LOADS = [0.5, 0.7, 0.9]
BANDWIDTHS = [12.5, 16.7, 50.0]
HEADLINE_STEPS = [1 + k * 0.05 for k in range(-4, 11)]
SATURATION_FILE = HERE / "saturation.json"


def nice_step(rate: float) -> float:
    """About 5% of the rate, rounded to 1, 2 or 5 times a power of ten."""
    target = rate * 0.05
    scale = 10 ** __import__("math").floor(__import__("math").log10(target))
    return min((s * scale for s in (1, 2, 5, 10)), key=lambda s: abs(s - target))


def sweep(workload: str, topology: str, policy: str, seed: int, rates: list[float]) -> tuple[float | None, list[dict]]:
    cases = [Case(workload, r, seed, policy, topology=topology) for r in rates]
    results = run_all(cases)
    lowest = results[cases[0]]["middle"]
    rows = [{"rate": c.rate, "stable": is_stable(m, lowest), "growth": round(m["growth"], 2),
             "middle_vs_lowest": round(m["middle"] / lowest, 2), "ttft_p50": round(m["ttft_p50"])}
            for c, m in results.items()]
    return saturation_rate([(r["rate"], r["stable"]) for r in rows]), rows


def stage_saturation() -> None:
    result = json.loads(SATURATION_FILE.read_text()) if SATURATION_FILE.exists() else {}
    for topology in ["8P4D", "6P6D", "4P8D"]:
        for workload in WORKLOADS:
            key = f"{workload}/{topology}"
            if key in result:
                continue
            coarse, rows = sweep(workload, topology, "w0", 1, COARSE)
            first_unstable = next((r["rate"] for r in rows if not r["stable"]), None)
            if coarse is None or first_unstable is None:
                print(f"{key}: no saturation in coarse sweep {rows}")
                continue
            step = nice_step(coarse)
            fine = [round(coarse + k * step, 4) for k in range(1, 100) if coarse + k * step < first_unstable - 1e-9]
            sat, rows = sweep(workload, topology, "w0", 1, COARSE + fine)
            result[key] = {"saturation_rate": sat, "rows": sorted(rows, key=lambda r: r["rate"])}
            print(f"{key}: saturation {sat} req/s", flush=True)
            SATURATION_FILE.write_text(json.dumps(result, indent=2) + "\n")


def sat(workload: str, topology: str = "8P4D") -> float:
    return json.loads(SATURATION_FILE.read_text())[f"{workload}/{topology}"]["saturation_rate"]


def rate(workload: str, load: float, topology: str = "8P4D") -> float:
    return round(sat(workload, topology) * load, 4)


def stage_main() -> None:
    cases = [
        Case(w, rate(w, load), seed, policy, mode)
        for w in WORKLOADS for load in LOADS for seed in SEEDS[load] for policy in POLICIES for mode in MODES
    ]
    print(f"main: {len(cases)} cases", flush=True)
    run_all(cases)


def stage_headline() -> None:
    result = {}
    for w in WORKLOADS:
        s0 = sat(w)
        rates = [0.25] + [round(s0 * f, 4) for f in HEADLINE_STEPS]
        result[w] = {}
        for policy in POLICIES:
            result[w][policy] = {}
            for seed in (1, 2, 3):
                s, rows = sweep(w, "8P4D", policy, seed, rates)
                result[w][policy][seed] = {"saturation_rate": s, "rows": rows}
        print(f"headline {w}: " + ", ".join(f"{p}={[v['saturation_rate'] for v in r.values()]}" for p, r in result[w].items()), flush=True)
    (HERE / "headline.json").write_text(json.dumps(result, indent=2) + "\n")


def stage_bandwidth() -> None:
    cases = [
        Case(w, rate(w, load), seed, policy, bandwidth=bw)
        for w in WORKLOADS for bw in BANDWIDTHS for load in SENSITIVITY_LOADS for seed in SEEDS[load]
        for policy in SENSITIVITY_POLICIES
    ]
    print(f"bandwidth: {len(cases)} cases", flush=True)
    run_all(cases)


def stage_topology() -> None:
    cases = [
        Case(w, rate(w, load, topo), seed, policy, topology=topo)
        for w in WORKLOADS for topo in ["6P6D", "4P8D"] for load in SENSITIVITY_LOADS for seed in SEEDS[load]
        for policy in SENSITIVITY_POLICIES
    ]
    print(f"topology: {len(cases)} cases", flush=True)
    run_all(cases)


STAGES = {"saturation": stage_saturation, "main": stage_main, "headline": stage_headline,
          "bandwidth": stage_bandwidth, "topology": stage_topology}

if __name__ == "__main__":
    for name in sys.argv[1:] or STAGES:
        start = time.time()
        STAGES[name]()
        print(f"== {name} done in {time.time() - start:.0f} s", flush=True)
