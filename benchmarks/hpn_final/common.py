# SPDX-License-Identifier: Apache-2.0
"""Shared workloads, run helpers and per-run metrics for the final experiments.

A case is one replay: a workload trace at a rate and seed, run under one
policy, transfer mode, bandwidth and topology. Each case writes metrics.json
next to its outputs, then compresses the large per-request files.
"""

import gzip
import json
import random
import shutil
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

# Lives in <root>/dynamo/benchmarks/hpn_final, with aisimulate checked out at <root>/aisimulate.
HERE = Path(__file__).parent.resolve()
DYNAMO = HERE.parents[1]
RUNNER = DYNAMO / "lib/mocker/examples/hpn_calibration/run_hpn.sh"
TEMPLATE = DYNAMO / "lib/mocker/examples/hpn_calibration/template.json"
SYSTEMS = DYNAMO.parent / "aisimulate/python/aisimulate/src/aisimulate_core/systems"
RUNS = HERE / "runs"

BLOCK_SIZE = 512
PROMPT_BLOCKS = 32  # 16,384 tokens
NUM_FAMILIES = 20
NUM_REQUESTS = 1000
PARALLEL = 8

# Shared prefix blocks out of 32: 0%, 50% and about 90%.
HITS = {"h0": 0, "h50": 16, "h90": 29}
OUTPUTS = {"short": [64], "medium": [400], "mixed": [64, 2000]}
WORKLOADS = [f"{h}-{o}" for h in HITS for o in OUTPUTS]

# None is the no-contention model: the fixed transfer delay, no NIC sharing.
POLICIES = {"none": None, "w0": 0.0, "w0.25": 0.25, "w1": 1.0, "w4": 4.0, "w1000": 1000.0}
TOPOLOGIES = {"8P4D": (8, 4), "6P6D": (6, 6), "4P8D": (4, 8)}


@dataclass(frozen=True)
class Case:
    workload: str
    rate: float
    seed: int
    policy: str = "w0"
    mode: str = "destination_missing"
    bandwidth: float = 25.0
    topology: str = "8P4D"
    tags: tuple = field(default=(), compare=False)

    @property
    def path(self) -> Path:
        mode = "dm" if self.mode == "destination_missing" else "fp"
        return RUNS / self.workload / self.topology / f"bw{self.bandwidth}" / mode / f"rate{self.rate}" / f"seed{self.seed}" / self.policy


def write_trace(path: Path, workload: str, rate_per_s: float, seed: int) -> None:
    """Poisson arrivals; each prompt is a family prefix plus unique blocks."""
    hit, output = workload.split("-")
    shared, outputs = HITS[hit], OUTPUTS[output]
    rng = random.Random(seed)
    next_hash = 0

    def fresh(count: int) -> list[int]:
        nonlocal next_hash
        hashes = list(range(next_hash, next_hash + count))
        next_hash += count
        return hashes

    families = [fresh(shared) for _ in range(NUM_FAMILIES)]
    t = 0.0
    with path.open("w") as out:
        for _ in range(NUM_REQUESTS):
            t += rng.expovariate(rate_per_s) * 1000.0
            row = {
                "timestamp": round(t, 3),
                "input_length": PROMPT_BLOCKS * BLOCK_SIZE,
                "output_length": rng.choice(outputs),
                "hash_ids": rng.choice(families) + fresh(PROMPT_BLOCKS - shared),
            }
            out.write(json.dumps(row) + "\n")


def experiment(case: Case) -> dict:
    config = json.loads(TEMPLATE.read_text())
    config["trace"] = "trace.jsonl"
    config["out_dir"] = "run"
    config["num_prefill_workers"], config["num_decode_workers"] = TOPOLOGIES[case.topology]
    engine = config["engine"]
    engine["timing_model"]["config"]["systems_paths"] = [str(SYSTEMS)]
    engine["kv_transfer_bandwidth"] = case.bandwidth
    engine["kv_transfer_timing_mode"] = case.mode
    weight = POLICIES[case.policy]
    if weight is None:
        del engine["kv_transfer_workers_per_nic"]
        config["router"] = {}
    else:
        config["router"] = {"transfer_load_weight": weight, "transfer_decision_log": str(case.path / "decisions.jsonl")}
    return config


def p(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def decision_metrics(path: Path) -> dict:
    """Within-decision mechanism: no cross-run comparison."""
    busy, chose_busy, overrode, conflict = [], [], [], []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        cands = d["candidates"]
        sel = next(c for c in cands if c["rank"] == d["selected_rank"])
        lightest = min(c["decode_blocks"] for c in cands)
        idle = [c for c in cands if c["receiving"] == 0]
        busy.append(any(c["receiving"] for c in cands))
        chose_busy.append(sel["receiving"] > 0)
        overrode.append(sel["decode_blocks"] > lightest)
        # Memory and network disagree: every lightest worker is receiving while some NIC is idle.
        conflict.append(bool(idle) and all(c["receiving"] > 0 for c in cands if c["decode_blocks"] == lightest))
    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    return {"busy_candidate": mean(busy), "chose_busy": mean(chose_busy), "overrode_memory": mean(overrode), "conflict": mean(conflict)}


def compute_metrics(case_dir: Path) -> dict:
    summary = json.loads((case_dir / "run/summary.json").read_text())
    records = [json.loads(l) for l in (case_dir / "run/requests.jsonl").read_text().splitlines()]
    records.sort(key=lambda r: r["arrival_time_ms"])
    quarter = len(records) // 4
    steady = records[quarter:]
    ttft = lambda rows: [r["ttft_ms"] for r in rows]
    transfer = [r["destination_activated_ms"] - r["destination_reserved_ms"] for r in steady]
    itl = [r["itl_ms"] for r in steady if r["itl_ms"] is not None]
    m = {
        "growth": statistics.median(ttft(records[3 * quarter :])) / statistics.median(ttft(records[quarter : 2 * quarter])),
        "middle": statistics.median(ttft(records[quarter : 3 * quarter])),
        "ttft_p50": p(ttft(steady), 0.5),
        "ttft_p99": p(ttft(steady), 0.99),
        "ttft_p99_full": summary["ttft_ms"]["p99"],
        "transfer_mean": statistics.mean(transfer),
        "transfer_p99": p(transfer, 0.99),
        "itl_mean": statistics.mean(itl),
        "itl_p99": p(itl, 0.99),
        "e2e_mean": statistics.mean(r["e2e_latency_ms"] for r in steady),
        "readmissions": summary["readmissions"]["decode"],
        "hit_prefill": summary["hit_rate"]["prefill"],
        "hit_decode": summary["hit_rate"]["decode_destination"],
        "completed": len(records),
    }
    if (case_dir / "decisions.jsonl").exists():
        m.update(decision_metrics(case_dir / "decisions.jsonl"))
    return m


def compress(path: Path) -> None:
    if path.exists():
        with path.open("rb") as src, gzip.open(f"{path}.gz", "wb", compresslevel=3) as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()


def run(case: Case) -> dict:
    """Run one case unless its metrics exist; return its metrics."""
    out = case.path
    metrics = out / "metrics.json"
    if metrics.exists():
        return json.loads(metrics.read_text())
    out.mkdir(parents=True, exist_ok=True)
    write_trace(out / "trace.jsonl", case.workload, case.rate, case.seed)
    (out / "experiment.json").write_text(json.dumps(experiment(case), indent=2) + "\n")
    with (out / "log.txt").open("w") as log:
        subprocess.run([str(RUNNER), str(out / "experiment.json")], check=True, stdout=log, stderr=log)
    result = compute_metrics(out)
    metrics.write_text(json.dumps(result, indent=2) + "\n")
    (out / "trace.jsonl").unlink()  # regenerated from workload, rate and seed
    compress(out / "run/requests.jsonl")
    compress(out / "decisions.jsonl")
    return result


def run_all(cases: list[Case]) -> dict[Case, dict]:
    cases = list(dict.fromkeys(cases))
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        return dict(zip(cases, pool.map(run, cases)))


# Saturation rule, unchanged from phase 2.
GROWTH_LIMIT = 2.0


def is_stable(m: dict, lowest_middle: float) -> bool:
    return m["growth"] <= GROWTH_LIMIT and m["middle"] <= GROWTH_LIMIT * lowest_middle


def saturation_rate(rows: list[tuple[float, bool]]) -> float | None:
    """The highest stable rate below the first unstable one."""
    rows = sorted(rows)
    first_unstable = next((r for r, ok in rows if not ok), None)
    stable = [r for r, ok in rows if ok and (first_unstable is None or r < first_unstable)]
    return max(stable, default=None)
