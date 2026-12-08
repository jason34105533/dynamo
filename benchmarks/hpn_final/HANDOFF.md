# Network-Aware Decode Routing in NVIDIA Dynamo: Engineering Handoff

CS598HPN final project. Written 2026-11-04 and updated 2026-12-06 for engineers and their AI agents picking up this work.

## Status

| Phase | State |
|---|---|
| Simulator and router changes | Done, pushed to both forks |
| Network term under `destination_missing` | Done, pushed to both forks |
| Pipeline validation | Done, on an uncalibrated trace |
| Calibration to the target machine | Done: live AIS timing, merged as PR #1. Two items remain before the benchmark (section 10, step 1). |
| Phase 2 preliminary results | Done: saturation for two workloads and a first policy comparison (section 17) |
| Benchmark | Done 2026-12-06: `dynamo/benchmarks/hpn_final` (section 18), commit `70f1660dd9` |

The final results are in section 18; the phase 2 preliminary runs are in section 17. Every other number in this document is one of three things, and each is labeled:

- a pipeline check
- a single-request performance-model query
- a hand calculation

The final experiments and their results are in section 18.

**`openspec/` and `results/` are not in any git repository.** They exist only on the project owner's machine. With only the two repos, you get all the code but not the specs, the baseline output, or the validation scripts. Ask the owner for those directories if you need them. Section 3 and Appendix A give you enough to run without them. The final experiments are the exception: they are in `dynamo/benchmarks/hpn_final`.

## 1. Research question

> Does instantaneous KV-transfer congestion carry routing information beyond Dynamo's decode memory-load signal, and under what conditions?

**Why the two signals can differ.** Dynamo's router books blocks when it selects a worker, so in-flight transfers already count in the block signal. The signals diverge when worker A holds many blocks through long-running residents and is receiving nothing, while worker B holds few blocks that are all still arriving. Memory load picks B. Network load picks A.

**Project premise (verified).** On `v1.6.1` and on main at `c80a17b463`, the Dynamo router has no bandwidth or instantaneous-congestion input. Word this carefully, because Dynamo does have related features:

- Experimental static topology taints exist (`kv_transfer_domain`, DEP #9118). They only look at whether workers share a domain, not at live load. So write "no bandwidth or instantaneous congestion input", not "Dynamo ignores the network".
- DEP #9118's Future Work proposes `decode_logit = decode_blocks + kv_transfer_weight*(latency + kv_bytes/bandwidth)`, using a static per-domain QoS table. It is not implemented.
- DEP #14780 defers bandwidth and latency estimation.

## 2. Repository layout

Both repos must be sibling directories, because Dynamo patches `aisimulate-core` to a relative path.

```text
<project-root>/
├── dynamo/        github.com/jason34105533/dynamo      branch HPN_Final
├── aisimulate/    github.com/jason34105533/aisimulate  branch HPN_Final
├── openspec/      local only: 6 specs and 2 archived changes
└── results/       local only: baseline, validation, smoke runs
```

| Repo | Upstream base | `HPN_Final` head |
|---|---|---|
| dynamo | `v1.6.1` (`0d9c24a8bf`) | `1a8336401a` |
| aisimulate | `v0.13.0` (`289f8fb2`) | `edcbc713` |

This is a matched pair: Dynamo `v1.6.1` pins `aisimulate-core =0.13.0`. All work must stay on these stable bases, not on main.

## 3. How to use the repos

### Setup

```bash
git clone -b HPN_Final https://github.com/jason34105533/dynamo.git
git clone -b HPN_Final https://github.com/jason34105533/aisimulate.git
```

Needs Rust and `protoc` (recorded versions: rustc 1.96.1, libprotoc 36.2, macOS arm64). With Homebrew's keg-only rustup:

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
```

The recipe traces are stored with Git LFS, so a fresh clone may hold only pointer files:

```bash
cd dynamo && git lfs pull --include="recipes/*/perf/traces/*.jsonl"
```

Whether the fork serves these LFS objects has not been tested. If it does not, fetch them from upstream `ai-dynamo/dynamo`.

### Run one experiment

The harness is `dynamo/lib/mocker/examples/hpn_replay.rs`. It takes one JSON file and resolves relative paths against that file's directory.

```bash
cd dynamo
cargo run --release -p dynamo-mocker --features replay-bench \
  --example hpn_replay -- /abs/path/experiment.json
```

This is the smoke test's configuration, with the timing mode changed to the primary one:

```json
{
  "trace": "trace.jsonl",
  "out_dir": "run",
  "block_size": 512,
  "num_prefill_workers": 8,
  "num_decode_workers": 4,
  "engine": {
    "backend": "vllm",
    "num_gpu_blocks": 4096,
    "max_num_batched_tokens": 131072,
    "max_num_seqs": 32,
    "kv_transfer_bandwidth": 25.0,
    "kv_transfer_bytes_per_token": 320000,
    "kv_transfer_timing_mode": "destination_missing",
    "kv_transfer_workers_per_nic": 1
  },
  "router": {
    "transfer_load_weight": 3.0,
    "transfer_decision_log": "/abs/path/decisions.jsonl"
  }
}
```

**Do not reuse its timing or memory values for benchmarking.** Benchmark runs start from the calibrated template below.

| Field | Meaning |
|---|---|
| `engine` | `MockerConfig` engine fields for both roles. `prefill_engine` and `decode_engine` override per role. |
| `kv_transfer_bandwidth` | NIC speed in GB/s. |
| `kv_transfer_workers_per_nic` | Workers sharing one NIC. Unset means the original fixed delay with no contention. `1` means a dedicated NIC per worker with sharing between transfers. |
| `kv_transfer_timing_mode` | `destination_missing` (primary: transfers only the blocks the destination lacks, as vLLM does) or `full_prompt` (comparison). Set it explicitly. |
| `router.transfer_load_weight` | The `w` in section 7. Default 0. |
| `router.transfer_decision_log` | Optional path for the JSONL decision log. Use an absolute path. |

### Run with calibrated timing

`lib/mocker/examples/hpn_calibration/template.json` holds the calibrated values from section 6. `run_hpn.sh` builds the Python environment the perf model needs and runs the harness with the `ais-live` feature:

```bash
dynamo/lib/mocker/examples/hpn_calibration/run_hpn.sh \
  dynamo/lib/mocker/examples/hpn_calibration/template.json
```

It needs `uv` as well as Rust and `protoc`. The first run takes about 15 minutes, for the environment and a release build. The template replays one 16K request and should give a 1578.25 ms prefill and a 171.80 ms handoff. To run your own workload, copy the template and change `trace`, `out_dir` and the worker counts. A copy in another directory also needs its relative `systems_paths` fixed. See the directory's `README.md` for details.

Traces use the Mooncake JSONL format with `timestamp`, `input_length`, `output_length` and `hash_ids`. `block_size` must match the trace's hash granularity, which is 512 tokens for the recipe traces.

### Outputs

Written to `out_dir`, containing only virtual-time values. Identical inputs produce byte-identical files because the harness uses `ReplayDeterminism::CanonicalV1`.

| File | Content |
|---|---|
| `summary.json` | Count, mean, p50, p99, max for `ttft_ms`, `itl_ms`, `e2e_ms`, `handoff_ms`, `reserve_wait_ms`, `transfer_ms`; plus `hit_rate` (`prefill`, `decode_destination`) and `readmissions` (`prefill`, `decode`, `requests_readmitted`) |
| `timing.json` | AIS runs only: each role's resolved perf-model config, and the dynamo and aisimulate commits behind the run |
| `requests.jsonl` | One `PerRequestRecord` per request, including `reused_input_tokens`, `prefill_worker_idx`, `decode_worker_idx`, `source_held_ms`, `destination_activated_ms`, `destination_missing_tokens`, `decode_route_overlap_tokens`, `admission_count` |
| Decision log | One row per decode decision: `time_ms`, `request_id`, `source_rank`, `source_nic`, `sending`, `request_blocks`, `selected_rank`, and per candidate `rank`, `nic`, `decode_blocks`, `active_requests`, `receiving`, `cached_blocks`, `transfer_blocks`, `network_cost`, `total_cost` |

`handoff_ms` is `destination_activated_ms - source_held_ms`, and it splits into two parts:

- `reserve_wait_ms`: waiting for decode memory, a memory signal.
- `transfer_ms`: time on the NICs, a network signal.

Report these two instead of `handoff_ms`.

### Tests

```bash
# from aisimulate/
cargo test -p aisimulate-core --lib replay::

# from dynamo/
cargo test -p dynamo-mocker --lib replay::
cargo test -p dynamo-kv-router --lib scheduling::
cargo test -p dynamo-custom-policy-builtin
cargo test -p dynamo-mocker --features replay-bench --test hpn_network_routing
cargo test -p dynamo-mocker --features replay-bench --example hpn_replay
```

Last recorded counts, all passing:

| Suite | Passed |
|---|---|
| `aisimulate-core` `replay::` | 457 |
| `dynamo-mocker` `replay::` | 129 |
| `dynamo-kv-router` `scheduling::` | 262 |
| `hpn_network_routing` | 9 |
| `hpn_replay` example, without `ais-live` | 16 |

The `dynamo-custom-policy-builtin` suite also passed. With `ais-live`, the `hpn_replay` example adds 3 tests that build the Qwen3-32B perf model. They need the environment from `run_hpn.sh`.

## 4. What we added compared with upstream

### Summary

| Capability | Upstream stable | `HPN_Final` |
|---|---|---|
| KV transfer timing | Fixed delay per request, no contention | Max-min fair sharing over per-worker NICs, optional |
| Router input | Decode blocks | Decode blocks, live per-NIC transfer counts and, under `destination_missing`, each candidate's cached prefix |
| Decode cost | `decode_blocks + active_term` | Adds `w × transfer_blocks × max(n_tx, n_rx)` |
| Source of a transfer at decode selection | Unavailable to the policy | Passed in metadata |
| Decision visibility | None | Per-decision JSONL log |
| Transfer size in the report | Not reported | `destination_missing_tokens` per request |
| Experiment entry point | Python/CLI paths | `hpn_replay` JSON harness |
| Timing | Polynomial, fixed or NPZ | Also live AIS op-level timing, behind the `ais-live` feature |

With `workers_per_nic` unset, output with `w=0` or `w=5` was byte-identical to the pre-change baseline. So upstream behavior is preserved unless you turn these features on.

### Bandwidth model

It is event-driven and fluid, with no time ticks. Rates are recomputed by progressive filling whenever a transfer starts, finishes or is canceled.

Example: transfer A needs 100 ms alone and starts at t=0. B also needs 100 ms and starts at t=10. A finishes at 190 and B at 200.

Measured with a 32,000-token prompt at 320,000 bytes per token and 25 GB/s:

| Case | Handoff |
|---|---|
| One transfer alone | 409.60 ms |
| Two transfers into the same receive NIC | 819.20 ms each |
| Two transfers into different receive NICs | 409.60 ms each |
| Four transfers into the same receive NIC | 1638.40 ms each |
| Four transfers into different receive NICs | 409.60 ms each |

NICs are full duplex. Each transfer uses its source's send side and its destination's receive side.

### Data flow

```text
NicTransfers (AISimulate)
  → TransferLoadView, bound through PlacementPolicy::bind_transfer_load
  → Dynamo decode placement reads the source rank from KvReplayMetadata.transfer_source
  → SchedulingRequest.transfer_load
  → context.transfer_congestion(worker) = max(n_tx, n_rx)
  → context.transfer_blocks(worker) = request_blocks - cached_blocks
  → DefaultScorer adds the network term, before the taint multiplier
```

A transfer counts as soon as it is planned at selection time, so decisions made at the same instant see each other. `PlacementPolicyBoundary` in `replayer.rs` must forward `bind_transfer_load`. It once dropped the call silently, and the network term had no effect on the real path.

### Pricing only the missing blocks

Under `destination_missing`, a transfer moves only the blocks the destination lacks. This matches vLLM 0.31.0, Dynamo's pinned version: `pull_scheduler.py:87` pulls `min(remote_num_tokens, num_prompt_tokens) - num_computed_tokens`, and a full hit sends only a notification.

The router has to estimate that number when it picks a worker, because the worker only computes it after selection. Plain Dynamo decode has no such estimate: its router index stays empty and it scores on load alone. We feed decode KV events into the decode router's index and read each candidate's cached prefix from it (`overlap.tier_overlap_blocks.device`).

The decode index turns on only when all three hold: `w > 0`, `destination_missing` timing, and `kv_transfer_workers_per_nic` set. Otherwise it stays empty, `cached_blocks` is 0, and routing and results match the previous behavior.

The estimate is used only for the network term. `decode_blocks` still counts the whole prompt, there is no cache credit, and the placement's reported overlap stays 0.

### Files

**aisimulate**

| Path | Change |
|---|---|
| `crates/core/src/replay/nic_transfers.rs` | New: fair-share model and `TransferLoadView` |
| `crates/core/src/replay/disagg.rs` | Routes transfers through NICs; plans at selection |
| `crates/core/src/replay/core/mod.rs` | `PlacementPolicy::bind_transfer_load`, no-op by default |
| `crates/core/src/replay/replayer.rs` | Boundary forwards the load view |
| `crates/core/src/replay/report.rs` | `destination_missing_tokens` in `PerRequestRecord` |
| `crates/core/src/replay/components/admission.rs` | `with_transfer_source` |
| `crates/core/src/engine/config.rs` | `kv_transfer_workers_per_nic`, positive validation |
| `python/aisimulate/src/aisimulate/config/engine.py`, `compiler.py` | `workers_per_nic` in YAML (never executed) |
| `docs/replay/topology-and-scheduling.md` | Documents the option |

**dynamo**

| Path | Change |
|---|---|
| `Cargo.toml` | `[patch.crates-io]` to `../aisimulate/crates/core` |
| `lib/kv-router/src/scheduling/types.rs` | `TransferLoad`, `SchedulingRequest.transfer_load` |
| `lib/kv-router/src/scheduling/config.rs` | `transfer_load_weight`, `transfer_decision_log` |
| `lib/kv-router/src/plugins/worker_selection/context.rs` | `transfer_congestion`, `transfer_blocks` |
| `lib/router-plugins/builtin/src/default/{scorer,parameters}.rs` | Network term, skipped at weight 0 |
| `lib/mocker/src/replay/offline/extensions/kv_router/{mod,composition}.rs` | Source rank, load view, decision log, decode index condition |
| `lib/mocker/src/replay/offline/extensions/kv_events/mod.rs` | Decode KV events captured and passed to the placement |
| `lib/mocker/examples/hpn_replay.rs` | Harness, extra summary fields |
| `lib/mocker/examples/hpn_replay/ais_timing.rs` | Live AIS timing for each role |
| `lib/mocker/examples/hpn_calibration/` | Calibrated template, `run_hpn.sh`, README |
| `lib/mocker/Cargo.toml` | `ais-live` feature |
| `lib/mocker/tests/hpn_network_routing.rs` | 9 end-to-end tests |
| `lib/router-plugins/builtin/tests/default_policy.rs` | Scorer tests |
| `lib/bindings/python/rust/llm/entrypoint.rs` | New fields (not compiled) |

### Commits

```text
aisimulate
  307afb37  feat: share host NIC bandwidth among P/D KV transfers
  aeee2b3f  feat: track per-NIC transfer load in P/D replay
  ce07a125  feat: give the decode policy its transfer source and NIC load
  33d33b73  fix: forward the NIC load view through the placement boundary
  33bc0318  feat: report the tokens a decode destination lacked
  edcbc713  fix: charge decode recompute after preemption as prefill
dynamo
  a47147381b  feat(mocker): add deterministic P/D replay harness
  87323cf67b  feat(kv-router): carry NIC contention into worker selection
  f77d1b094b  feat(router-plugins): add network cost to default worker scoring
  d7c66b99c3  test(mocker): cover network-aware decode routing end to end
  a8c99cd36b  feat(mocker): log decode routing decisions to JSONL
  2c3a7e212e  feat(mocker): index decode KV events when the network term needs them
  cf4bbf3530  feat(router-plugins): charge network cost for the blocks a candidate lacks
  42cdf3bb9a  test(mocker): run the KV event drop test without a selector seed
  1a8336401a  Merge pull request #1 from yardboy27/hpn-ais-calibration
    387994bee2  feat(mocker): add ais-live timing to hpn_replay
    ead79cba2d  feat(mocker): report readmissions in hpn_replay summary
    4c3bda3d05  chore(mocker): add calibrated HPN template and runner
    d7cf992125  fix(mocker): harden ais-live timing and run_hpn.sh after review
    bc4d5b34ee  fix(mocker): address adversarial review of run_hpn.sh and provenance
    04afb447dc  feat(mocker): split handoff time and report hit rates in summary
    a4ac38db27  fix(mocker): measure the destination hit rate in whole blocks
```

AISimulate main gained P/D max-min sharing in PR #616 (`865bea8f`, 2026-10-28), but no release contains it. Cherry-picking it onto stable conflicts in 9 files, so we wrote our own. The upstream docs on stable correctly say contention is not modeled.

## 5. Target machine

**The assumed hardware is a hypothetical scenario based on NSCC ASPIRE 2A Cray EX GPU nodes. We have no access to the machine, and nothing here was measured on it.** The specification below came from the project owner.

| Item | Specification |
|---|---|
| Nodes | 64 |
| Blade | HPE Cray EX235n |
| CPU | 1× AMD EPYC 7713 (64 cores, 2.0 GHz) |
| GPU | 4× NVIDIA A100 40GB SXM4, 160 GB per node |
| System memory | 512 GB DDR4 ECC |
| Local storage | None (diskless) |
| NIC | 2× 100G HPE Slingshot |
| Fabric | Dragonfly, Slingshot switches |
| Software | RHEL 8, Altair PBS Professional, HPE Cray MPICH |

### Modeling decisions

| Decision | Value | Reason |
|---|---|---|
| Worker | 1 per node, 4 GPUs, TP=4, DP=1 | Owner's choice. Workers do not compete for a NIC. |
| NIC | 2×100G fused into one 25 GB/s link | Owner's choice, knowing it assumes even TP-rank split |
| Topology | 8P4D, 12 nodes | Fits within 64 nodes |
| Fabric | Not modeled, only NIC edges | Non-blocking core assumed |
| KV tiers | GPU only, no offload | Diskless nodes; host-memory tier left off |
| Router queueing | Off | Dynamo's default. Decode does not track prefill tokens, so it never counts as busy. |

**Distortions from fusing the NICs.** Fusing assumes the 4 TP ranks split evenly across the 2 NICs. A 3-1 split is equivalent to about 16.7 GB/s and all ranks on one NIC to 12.5 GB/s, so these can be swept as bandwidth values. NIC selection is a static deployment setting (`VLLM_GPU_NIC_PCIE_MAPPING`, `VLLM_NIC_SELECTION_VARS`, `UCX_NET_DEVICES`), not a router decision. The sampled recipes target UCX; Slingshot's actual transport is not modeled.

## 6. How the simulator models inference

It does not run the model or a GPU. It is a scheduler driven by lookups. The model and GPU affect results only through three values:

| Value | Used for | Qwen3-32B on A100 40GB × 4 |
|---|---|---|
| Compute time | Prefill and per-step decode duration | 32K prefill about 3950 ms; decode step about 16–108 ms by batch and context |
| KV bytes per token | Transfer volume | 262,144 (65,536 per TP shard × 4) |
| KV capacity | How much fits on a worker | 439 blocks of 512 on prefill, 534 on decode |

Capacity assumes 90% memory use with memory overridden to 40 GiB. That 90% is our assumption. The two roles differ because prefill's 40,960-token batch needs a larger activation reserve. An 8,192-token batch with 32 sequences would give 519 blocks, which section 9's hand estimates use.

### Timing sources

| Source | Behavior | Use |
|---|---|---|
| Polynomial | Default. Synthetic, with no notion of model or GPU. Decode time depends on memory utilization only. | What the smoke test used. **Not for benchmarking.** |
| Fixed | Constant durations | Hides the cost of memory imbalance. Not for benchmarking. |
| AISimulate op-level model | Interpolates operation tables measured on real GPUs, for a given model, system, backend and parallelism | **Required for benchmarking.** Wired in live through `ais-live`. |

### Why the smoke configuration cannot be a baseline

- Polynomial prefill for 32K comes to about 966 ms, about 4× below the performance model's 3950 ms.
- `num_gpu_blocks: 4096` is nearly 8× the 534 decode blocks the target machine has.
- `320000` bytes per token and 25 GB/s were placeholders. Use `262144`.

### Calibrated timing (done)

The harness now calls the perf model live. With the `ais-live` feature, a role whose `timing_model` is `{type: external, provider: "ais", config: ...}` gets its timing from `ForwardPassPerfModel::best_available`, with `op_level` and `deny`. This is the constructor AISimulate's perf-model rules require. There is no lookup table, so there is no interpolation error, and cached tokens are priced: 32K at 57 of 64 blocks cached comes to 597.38 ms.

The harness matched direct perf-model queries on 25 of 25 checks (prefill cold and with hits, transfer and decode ITL). That shows the wiring is right, not that A100 timing is accurate.

Calibrated values, in `template.json`:

| Field | Prefill | Decode | Source |
|---|---|---|---|
| `num_gpu_blocks` | 439 | 534 | `estimate_kv_cache`, 40 GiB, 90%, the role's batch limits |
| `max_num_batched_tokens` | 40,960 | 2,048 | Prefill: one-shot prompts. Decode: vLLM 0.31.0's A100 default |
| `max_num_seqs` | 256 | 256 | vLLM 0.31.0's A100 default |
| KV bytes per token | 262,144 | 262,144 | 65,536 per TP shard × 4 |

The NPZ path is no longer needed. Its prefill ignored cached tokens, which roughly halved the cost at high hit rates.

Distortions that remain:

- Timing uses the 80 GB part's memory bandwidth. See section 10, step 1.
- The timing data is for vLLM 0.14.0.
- The mock scheduler gives the timing model batch means, not each request's own values.
- A decode worker's recompute after preemption is priced as a prefill of the prompt (fixed in `edcbc713`). Recomputed output tokens are not priced as prefill, the same as on aggregated workers.
- Prefill beyond 16,384 tokens is extrapolated, because the context-attention data stops there.

## 7. What `w` means

```text
cost = decode_blocks + active_term + w × transfer_blocks × max(n_tx, n_rx)
transfer_blocks = max(request_blocks - cached_blocks, 0)
```

`cached_blocks` is the router's estimate of the prompt prefix the candidate already holds, and is 0 under `full_prompt`. `n_tx` is the number of transfers the source NIC is sending. `n_rx` is the number the candidate's NIC is receiving. Lowest cost wins, and with default temperature 0 ties are broken randomly. `active_term` is `decode_active_request_weight × active_requests`, whose default weight is 0.

`w` is an exchange rate between memory and network. Suppose worker A has Δ fewer blocks than B, but A's NIC has one more transfer. With equal `transfer_blocks`, the router picks B when `w × transfer_blocks > Δ`.

| `w` | Behavior |
|---|---|
| `0` | Original Dynamo: memory only |
| `1` | Accepts up to one transfer's worth of memory imbalance to avoid one in-flight transfer |
| Very large | Network first; memory only breaks ties |

The term estimates the time a transfer loses to contention. Under fair sharing with `n` others it takes `(1+n)` times as long, so the extra time is `n` times a duration proportional to `transfer_blocks`.

It uses transfer counts rather than measured bandwidth on purpose. When the cluster is dedicated to inference, the transfers come from the router's own decisions, so it can know the traffic without collecting telemetry. This is simple and intuitive.

**NIC congestion and cache are multiplied into one term.** With an idle network, cache has no effect. With a full hit, NIC load has no effect. When the network is busy, a candidate with more cache costs less, so `w` cannot tune the two separately. To separate them in analysis, use the 0% cache-hit runs, where only the NIC matters, and the per-candidate fields in the decision log.

**Routing can only avoid destination congestion.** The source is already fixed when the decode worker is chosen, so `n_tx` is the same for every candidate. If only the source NIC is busy, candidates differ only by their missing blocks, so those decisions should not be counted as avoiding congestion. Source-side congestion cannot be routed around.

## 8. Model selection

**Decision: Qwen3-32B**, confirmed by the project owner.

| Model | Result on 4× A100 40GB |
|---|---|
| **Qwen3-32B** | Weights 15.3 GiB per GPU, fits. Context limit 40,960. |
| Llama-3.1-70B | Non-KV memory exceeds the limit, so there is no room for KV |
| Llama-3.1-8B | Fits, but 4 GPUs for an 8B model is unrealistic |
| Nemotron-3-Nano-30B-A3B | Longer context, but our query failed on MoE parallelism settings. Not evaluated. |

Performance-model results for Qwen3-32B, TP=4:

| Prompt tokens | 1,024 | 4,096 | 8,192 | 16,384 | 32,768 |
|---|---|---|---|---|---|
| Prefill (ms) | 97 | 330 | 711 | 1578 | 3950 |

| Decode step (ms) | Context 1,024 | Context 8,192 | Context 32,768 |
|---|---|---|---|
| Batch 1 | 16.0 | 16.9 | 18.2 |
| Batch 8 | 17.1 | 19.7 | 27.8 |
| Batch 16 | 17.6 | 22.7 | 39.7 |
| Batch 32 | 18.4 | 28.8 | 62.0 |
| Batch 64 | 21.2 | 39.4 | 107.9 |

### A100 distortions to report

- AISimulate's `a100_sxm.yaml` describes the **80GB, 8-GPU** part. Capacity can be overridden with `gpu_memory_capacity_bytes_override`, but timing cannot. The file's memory bandwidth is 2.04 TB/s, and the 40GB part is lower (about 1.6 TB/s per public specs, verify before citing). Timings may be optimistic.
- Timing data is for vLLM 0.14.0, the only queryable version on this system. It is old relative to Dynamo `v1.6.1`.

## 9. When the NIC matters

**Main conclusion: on this machine the NIC becomes the bottleneck only with high cache hit and short output. Elsewhere its utilization is mostly below 25%.** So the benchmark must map where the network term helps. It cannot rely on one workload.

The table is a **hand estimate, not a simulation**, for 8P4D at 25 GB/s with batch size 1 for prefill. Capacity is in requests per second:

- `capP = P / prefill_time`
- `capNIC = D / transfer_time`
- `capD = D × (residents per worker) / (output × decode_step)`

`ρ_rx`, the receive NIC's utilization, is evaluated at the lowest of the three.

| Prompt | Hit | Output | Prefill ms | Transfer ms | capP | capNIC | capD | Bottleneck | `ρ_rx` |
|---|---|---|---|---|---|---|---|---|---|
| 8K | 0% | 64 | 711 | 86 | 11.25 | 46.57 | 69.25 | Prefill | 0.24 |
| 8K | 0% | 400 | 711 | 86 | 11.25 | 46.57 | 10.59 | Decode | 0.23 |
| 8K | 0% | 2000 | 711 | 86 | 11.25 | 46.57 | 1.88 | Decode | 0.04 |
| 8K | 50% | 64 | 381 | 86 | 20.98 | 46.57 | 69.25 | Prefill | 0.45 |
| 8K | 50% | 400 | 381 | 86 | 20.98 | 46.57 | 10.59 | Decode | 0.23 |
| 8K | 50% | 2000 | 381 | 86 | 20.98 | 46.57 | 1.88 | Decode | 0.04 |
| 8K | 90% | 64 | 101 | 86 | 79.05 | 46.57 | 69.25 | **NIC** | 1.00 |
| 8K | 90% | 400 | 101 | 86 | 79.05 | 46.57 | 10.59 | Decode | 0.23 |
| 8K | 90% | 2000 | 101 | 86 | 79.05 | 46.57 | 1.88 | Decode | 0.04 |
| 16K | 0% | 64 | 1578 | 172 | 5.07 | 23.28 | 35.92 | Prefill | 0.22 |
| 16K | 0% | 400 | 1578 | 172 | 5.07 | 23.28 | 5.50 | Prefill | 0.22 |
| 16K | 0% | 2000 | 1578 | 172 | 5.07 | 23.28 | 1.03 | Decode | 0.04 |
| 16K | 50% | 64 | 902 | 172 | 8.87 | 23.28 | 35.92 | Prefill | 0.38 |
| 16K | 50% | 400 | 902 | 172 | 8.87 | 23.28 | 5.50 | Decode | 0.24 |
| 16K | 50% | 2000 | 902 | 172 | 8.87 | 23.28 | 1.03 | Decode | 0.04 |
| 16K | 90% | 64 | 212 | 172 | 37.80 | 23.28 | 35.92 | **NIC** | 1.00 |
| 16K | 90% | 400 | 212 | 172 | 37.80 | 23.28 | 5.50 | Decode | 0.24 |
| 16K | 90% | 2000 | 212 | 172 | 37.80 | 23.28 | 1.03 | Decode | 0.04 |
| 32K | 0% | 64 | 3950 | 344 | 2.03 | 11.64 | 17.98 | Prefill | 0.17 |
| 32K | 0% | 400 | 3950 | 344 | 2.03 | 11.64 | 2.87 | Prefill | 0.17 |
| 32K | 0% | 2000 | 3950 | 344 | 2.03 | 11.64 | 0.52 | Decode | 0.04 |
| 32K | 50% | 64 | 2383 | 344 | 3.36 | 11.64 | 17.98 | Prefill | 0.29 |
| 32K | 50% | 400 | 2383 | 344 | 3.36 | 11.64 | 2.87 | Decode | 0.25 |
| 32K | 50% | 2000 | 2383 | 344 | 3.36 | 11.64 | 0.52 | Decode | 0.04 |
| 32K | 90% | 64 | 549 | 344 | 14.56 | 11.64 | 17.98 | **NIC** | 1.00 |
| 32K | 90% | 400 | 549 | 344 | 14.56 | 11.64 | 2.87 | Decode | 0.25 |
| 32K | 90% | 2000 | 549 | 344 | 14.56 | 11.64 | 0.52 | Decode | 0.04 |

When decode memory saturates first, this simplifies to:

```text
ρ_rx ≈ time to fill decode memory through the NIC / (output_length × decode_step)
```

The numerator is about 2.8 s (69.7 GB ÷ 25 GB/s) and does not depend on prompt length.

### What follows

- **Output length** sets the NIC's upper bound and matters far more than prompt length.
- **Prompt length** mainly sets the absolute time of each transfer.
- **Cache hit** is decisive. It makes prefill faster while the transfer stays the same size. Without cache, transfer is only 9–12% of prefill time. At 90% hit it is 63–85%.
- **The table assumes `full_prompt`.** Under `destination_missing`, the primary mode, only blocks missing at the destination are transferred, and plain decode routing does not chase cache. This may shrink the NIC-bottleneck region, and the main experiment will measure it.
- **Real traces may show little gain.** After filtering to the context limit, the formula gives `ρ_rx` of about 0.09 (chat) and 0.03 (agent), from median outputs. Tail behavior and bursts can still matter.

| Trace (15% subset) | Kept within 40,960 | Input p50 / p90 | Output p10 / p50 / p90 | Ideal prefix hit |
|---|---|---|---|---|
| `8k_1k_70kv_chat` (`recipes/kimi-k2.6`) | 1360 of 1805 | 4,841 / 28,172 | 74 / 1,029 / 1,682 | 0.54 |
| `64k_400_90kv_agent` (`recipes/deepseek-v4`) | 1522 of 3541 | 11,293 / 28,230 | 239 / 2,793 / 7,288 | 0.87 |

Filtering discards the longest prompts and distorts these distributions, especially for the agent trace. Report that.

## 10. Benchmark plan

### Primary variables

| Variable | Levels | Purpose |
|---|---|---|
| Load | 30 / 50 / 70 / 90% of the workload's saturation rate | Gain should vary with load |
| Cache hit | 0 / 50 / 90% | Controls transfer time relative to prefill |
| Output length | 64 / 400 / mixed (64 + 2000) | The mix is where memory load and congestion disagree most, which is the research question directly |
| Routing | `w` = 0, 0.25, 1, 4, very large, plus the no-contention model | Whether an optimal `w` exists and is stable across workloads |
| Transfer charging | `destination_missing` (primary) / `full_prompt` (comparison) | Owner's decision: both in the main experiment |

The total is 3 × 3 × 4 × 6 × 2 = **432 configurations**. Prompt length in the main grid is fixed at 16K. The mix's split is an initial choice: 50/50 by request count.

### Secondary variables

Change one at a time, around the region where the main experiment shows an effect:

| Variable | Levels |
|---|---|
| NIC bandwidth | 100 / 200 / 400 Gbps |
| P:D ratio, 12 nodes fixed | 8P4D / 6P6D / 4P8D |
| Prompt mix | Fixed 16K / 4K + 32K mix |
| Arrival pattern | Poisson / bursty |

### Held fixed

Model, GPU, TP=4, vLLM, router temperature 0, no router queueing, block size 512, `kv_event_lag_ms` 0.

The owner decided against two extra variables: KV event lag, and a run that transfers under `destination_missing` while scoring on the full prompt.

### Arrivals

Use open-loop arrivals. The recipe traces have no timestamps, because the recipes replay them at fixed concurrency through AIPerf. Fixed concurrency throttles itself, which hides overload. Add Poisson timestamps with a script. Rows without timestamps have not been tested in this harness.

### Baseline: the no-contention model

This is `kv_transfer_workers_per_nic` unset, the original fixed delay. It does two jobs:

- It sets the most any routing change could recover.
- It quantifies how much the stable simulator underestimates handoff, which is a result by itself.

### Metrics

| Category | Metric | Answers |
|---|---|---|
| Benefit | TTFT p50/p99, handoff mean/p99 | Did it get faster |
| Cost | ITL, E2E, per-worker memory imbalance, preemption count | What imbalance costs |
| Headline | Maximum request rate meeting the SLO | One number to compare policies. SLO thresholds are not chosen yet. |
| Mechanism | `ρ_rx`; share of decisions differing from `w=0`; share where the lightest worker is not the least congested | Why it did or did not help |
| Ceiling | Actual gain ÷ (`w=0` − no-contention) | How much available gain was captured |

The decision log supplies the mechanism metrics. Do not compare decisions across runs: one different choice changes later loads and random tie-breaks, and in practice about 75% of decisions then differ, the rate for random picks among 4 workers. Measure the mechanism within each decision instead, as section 17 does. Preemptions appear as `readmissions` in `summary.json`. Also report the realized `hit_rate` beside the target, since 512-token blocks round 90% down to about 88% and eviction can lower it further. Prefill `hit_rate` can read high when `readmissions.prefill` is above 0, because a readmitted request reuses what it computed itself.

### Falsifiable hypotheses

1. **H1:** With no cache or long outputs, gain is near 0, because `ρ_rx` is too low.
2. **H2:** Gain follows an inverted U with load. At low load there is nothing to avoid. When all NICs are saturated there is nowhere to go.
3. **H3:** Mixed output lengths give clearly more gain than a single length. This most directly answers the research question.
4. **H4:** Very large `w` worsens ITL, so the best `w` lies in the middle.
5. **H5:** Gain is smaller when P < D, because congestion moves to the source, where routing cannot avoid it.

### Steps

1. **Calibrate.** Timing, capacity and batch limits are done (section 6), and decode recompute after preemption is now priced (`edcbc713`). Decode speed stays at `decode_speedup_ratio` 1.0 by the owner's decision, so decode runs about 15–25% fast on the 80 GB part's bandwidth, which makes the NIC look somewhat more important. Revisit it only if results call for it, and report both settings if it changes. Two items remain:
   - **32K prefill is extrapolated.** The main grid uses 16K. Label results that use 32K.
   - **SLO thresholds** for the headline metric are not chosen.
2. **Find saturation.** For each workload, sweep load at `w=0`. Done for two workloads (section 17); the same script covers new ones.
3. **Main experiment.** Run 432 configurations. Use the same seeds across all policies for paired comparison. Start with 3 seeds (1,296 runs). Measure the runtime before deciding on 5 (2,160 runs).
4. **Sensitivity.** Vary the secondary variables around the effective region.
5. **Realism check.** Run the filtered chat and agent traces once each.

### Reporting rule

**The owner accepts that gain may be near 0 in many scenarios, and those results must be reported as they are.** The question is under what conditions the signal helps, so null results are findings. Do not narrow the workload to high-hit, short-output regions to produce an improvement figure. If any such subset is highlighted, state that it was selected.

## 11. Pipeline check results

These show the pipeline runs. **They are not research results.** The trace is synthetic with one seed, timing is uncalibrated, and `w=3` is arbitrary.

8P4D, 25 GB/s, 49 decisions. All 6 consistency checks passed, and reruns were byte-identical.

| | Handoff mean / p99 (ms) | TTFT mean / p99 (ms) | ITL (ms) | Chose a busy NIC | Chose a non-lightest worker |
|---|---|---|---|---|---|
| `w=0` | 259.2 / 506.3 | 724.1 / 1447.0 | 6.72 | 8 | 0 |
| `w=3` | 235.8 / 417.9 | 700.7 / 1358.1 | 6.70 | 0 | 3 |

Only 3 decisions avoided the lightest worker, so the network term may act mostly as a tie-breaker. That has not been verified.

### Missing-blocks change

A check that the change works on a shared-prefix trace, using `results/destination_missing/`: 8P4D, 400 requests, one seed, uncalibrated timing, 1024 decode blocks to force eviction.

**Regression.** Against the previous commit, `destination_missing` at `w=0` and `full_prompt` at `w=0` and `w=3` are identical. `destination_missing` at `w=3` changed the worker on 217 of 400 decisions, many of them knock-on effects of earlier changes.

| `destination_missing`, `w=3` | Before | After |
|---|---|---|
| Transfer mean / p99 (ms) | 209.6 / 530.8 | 208.2 / 463.0 |
| TTFT mean / p99 (ms) | 504.9 / 1473.9 | 503.6 / 1394.0 |

**Blocks to transfer.** The router's estimate for the selected worker matched the blocks the worker actually lacked on all 400 decisions: 303 cold, 88 partial hits and 9 full hits. 61 decisions involved a prefix that had been evicted. This confirms the data path works at zero event lag. It does not predict accuracy on a real system.

**Transfer rate against `25/(1+n)`.** Actual rates run above the estimate at `n=1` because the other transfer often finishes early. There are too few congested decisions here to judge `n`, and none at `n≥2`.

| `n` at decision | Estimated (GB/s) | Actual mean (GB/s) | Transfers |
|---|---|---|---|
| 0 | 25.0 | 24.3 | 379 |
| 1 | 12.5 | 16.1 | 12 |

## 12. Known limits and unverified items

**Model limits**

- No protocol overhead, incast collapse, memory-registration latency, or other traffic on the NIC.
- Fabric contention is not modeled, only NIC edges.
- The router reads oracle state from the simulator. A production frontend provides no such NIC data, so this exists only on the simulation path.
- All NICs run at the same speed.
- `n` ignores how much the other transfers have left and where they are bottlenecked.
- KV events reach the router with no lag, and NIC counts drop as soon as a transfer finishes. A real router would see both later. Whether Dynamo has a transfer-completion signal has not been checked.
- vLLM's `kv_recompute_threshold` (64 tokens by default) is not modeled. It is smaller than one 512-token block.

**Not yet run**

- `workers_per_nic` through YAML and the Python bindings. The JSON harness does not depend on them.
- `lib/bindings/python/rust/llm/entrypoint.rs` changes were never compiled.
- `run_hpn.sh` on Linux, where it adds the venv's library directory to `LD_LIBRARY_PATH`.
- The router queue path, which is out of scope.
- The fuse assumption on real machines.

## 13. Conventions for this project

- **Commit messages and PR bodies must contain no AI-tool footprint**: no `Co-Authored-By` trailers naming an AI and no "generated with" lines. This overrides any default attribution from your tooling.
- Develop on `HPN_Final`, on top of the stable tags. Do not base work on main.
- Make small commits, one per logical step, and push each. Do not rewrite pushed history.
- Commit only when asked.
- Answer questions by tracing the local code before surveying the web. Keep scope narrow.
- Both forks are public, and the owner wants them kept that way.
- Do not add an upstream remote. Check out a tag if you need the original code.
- Read each repo's `AGENTS.md`. AISimulate's has required reads before perf-model changes.

## 14. Text to correct in the project write-up

- "No contention" in AISimulate is correct on stable. Scope it to stable, because main gained sharing in late October 2026.
- "Picks the most free KV memory" is imprecise. It uses active blocks.
- Use "no bandwidth or instantaneous congestion input", since static topology taints exist.
- Contribution (1) should say a per-worker NIC concurrency model, not "shared-NIC".
- Check `kv.fetch` "v0.1". AISimulate says `kv.fetch@1.0`, and the P/D decode pool ignores the hint.
- Cite DEP #9118 and NetKV.

## 15. Related work

- **DEP #9118:** see section 1. Our difference is live transfer contention rather than a static QoS table.
- **DEP #14780:** defers bandwidth and latency estimation.
- **NetKV** (arXiv 2606.03910): a custom fat-tree simulator whose contention term `n_inflight(p)` is per source and tier. Our notes say a static tier map gives most of its gain and dynamic congestion about 0, which is directly relevant to H1–H3. Those figures came from a model-generated summary, so **read the paper before citing them**.

## 16. Review questions and answers

| Item | Answer |
|---|---|
| Transfer-size score | Fixed: see "Pricing only the missing blocks" in section 4. |
| Decision log | `total_cost` leaves out overlap credit, host and disk credit, and the taint multiplier, which are all inactive in our configuration, so it matches the scorer here. It would not if those were turned on. `network_cost` uses the new formula. |
| Simulator cost, planned-transfer lookup | These only affect how fast the simulator runs, not its results. Our experiments do not need the simulator to be fast, so we are leaving them. |
| NIC mapping | Deliberate. We model ASPIRE 2A with each node's 4 GPUs as one worker and its 2 NICs as double bandwidth, assuming TP ranks split evenly. With `workers_per_nic` at 1, the consecutive-rank grouping has no effect. Anything lower-level is out of scope. |

## 17. Phase 2 preliminary results (2026-11-05)

First research data, for the phase 2 report. All runs use the calibrated template (section 6), `destination_missing`, 8P4D at 25 GB/s, aisimulate `edcbc713` and dynamo `1a8336401a`.

### Workloads

1000 requests with Poisson arrivals. Prompts are 16K (32 blocks); outputs are 64 or 2000 tokens, half each. Each prompt takes a prefix from one of 20 families.

| Workload | Shared prefix | Realized prefill hit | Realized decode-destination hit |
|---|---|---|---|
| `hit90` | 29 of 32 blocks | about 0.88 | about 0.61 |
| `hit0` | none | 0 | 0 |

A hit means a worker already holds KV for part of the prompt, so that part needs no recompute or transfer. For example, when many requests start with the same long system prompt, the first one computes its KV and later ones reuse it. Three hits appear here:

| Name | Meaning | What it saves |
|---|---|---|
| `hit90`, `hit0` | The trace design: the share of each prompt shared with other requests. It does not guarantee a hit. | Nothing by itself |
| Prefill hit | The share of prompt tokens the prefill worker actually reused | Prefill compute time |
| Decode-destination hit | The share the decode worker already held before the transfer | KV transfer volume |

The prefill hit stays near the design because the prefill router sends requests with the same prefix to the same worker. The decode-destination hit is lower because plain decode routing looks only at memory load, not at which worker holds the prefix. Under `destination_missing` it is still why `hit90` transfers are short: the destination already holds about 60% of the prompt.

### Saturation

Swept at `w=0` with one seed, in steps of 0.1 req/s near the knee. A rate counts as stable when both hold:

- the median TTFT of the last quarter of arrivals is at most twice that of the second quarter, so the queue is not growing;
- the median TTFT of the middle half is at most twice that at the lowest rate, so requests are not all waiting.

The first quarter is skipped because cold prefix caches make it slow at high rates even when the system keeps up. The saturation rate is the highest stable rate below the first unstable one. An earlier rule compared the last quarter with the first; it gives the same rates for these two workloads but failed on short outputs (see below).

| Workload | Saturation (req/s) | First unstable rate | TTFT p50 at saturation | TTFT p50 one step above |
|---|---|---|---|---|
| `hit90` | 2.2 | 2.3 | 311 ms | 442 ms |
| `hit0` | 1.8 | 1.9 | 1810 ms | 6062 ms |

Decode memory is the bottleneck in both: waiting for decode memory (`reserve_wait_ms`) rises first. In `hit90`, decode readmissions also climb past 2.0 req/s.

### Policy comparison

Loads are 50, 70 and 90% of saturation. Each policy replays the same three seeded traces, and the tables show means over seeds. `w=0.25` was also run and falls between `w=0` and `w=1`. "Chose a busy NIC" is the share of decisions whose selected worker's NIC was already receiving. "Overrode memory" is the share where the selected worker was not among the lightest by decode blocks.

**`hit90@50%`, 1.1 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 71.6 / 193.2 | 260 / 1779 | 21.9 | 0.0 | 0.8% | 0.0% |
| `w=1` | 71.2 / 193.1 | 260 / 1780 | 21.9 | 0.0 | 0.3% | 0.1% |
| `w=4` | 70.9 / 193.1 | 259 / 1780 | 21.9 | 0.0 | 0.4% | 0.3% |
| `w=1000` | 70.7 / 193.1 | 259 / 1780 | 21.9 | 0.0 | 0.0% | 0.5% |
| No contention | 71.7 / 193.1 | 260 / 1779 | 21.9 | 0.0 | — | — |

**`hit90@70%`, 1.54 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 76.6 / 206.2 | 267 / 1778 | 24.3 | 0.0 | 2.0% | 0.0% |
| `w=1` | 75.6 / 195.1 | 267 / 1781 | 24.3 | 0.3 | 0.8% | 0.1% |
| `w=4` | 75.2 / 195.0 | 267 / 1782 | 24.3 | 0.0 | 0.5% | 0.1% |
| `w=1000` | 73.7 / 195.2 | 266 / 1781 | 24.2 | 0.0 | 0.1% | 0.5% |
| No contention | 76.0 / 195.0 | 267 / 1778 | 24.3 | 0.0 | — | — |

**`hit90@90%`, 1.98 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 79.4 / 256.1 | 276 / 2998 | 27.5 | 2.3 | 3.3% | 0.0% |
| `w=1` | 77.5 / 198.3 | 276 / 3000 | 27.3 | 3.0 | 1.1% | 0.2% |
| `w=4` | 76.4 / 199.9 | 276 / 3670 | 27.4 | 5.7 | 1.1% | 0.7% |
| `w=1000` | 79.2 / 198.2 | 276 / 2357 | 27.2 | 3.0 | 0.3% | 2.5% |
| No contention | 75.6 / 198.1 | 276 / 2312 | 27.3 | 3.7 | — | — |

**`hit0@50%`, 0.9 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 185.9 / 311.6 | 1792 / 1918 | 20.9 | 0.0 | 2.9% | 0.0% |
| `w=1` | 182.2 / 208.4 | 1791 / 1825 | 20.9 | 0.0 | 0.4% | 0.9% |
| `w=4` | 181.5 / 193.2 | 1790 / 1811 | 20.9 | 0.0 | 0.0% | 1.1% |
| `w=1000` | 181.5 / 193.2 | 1790 / 1811 | 20.9 | 0.0 | 0.0% | 1.1% |
| No contention | 181.5 / 193.2 | 1791 / 1811 | 20.9 | 0.0 | — | — |

**`hit0@70%`, 1.26 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 190.4 / 335.7 | 1796 / 1954 | 22.7 | 0.0 | 4.8% | 0.0% |
| `w=1` | 182.9 / 201.0 | 1795 / 1824 | 22.7 | 0.0 | 0.4% | 0.8% |
| `w=4` | 182.3 / 194.3 | 1794 / 1817 | 22.7 | 0.0 | 0.0% | 1.6% |
| `w=1000` | 182.3 / 194.3 | 1794 / 1817 | 22.7 | 0.0 | 0.0% | 1.6% |
| No contention | 182.3 / 194.3 | 1794 / 1817 | 22.7 | 0.0 | — | — |

**`hit0@90%`, 1.62 req/s**

| Policy | Transfer mean / p99 (ms) | TTFT p50 / p99 (ms) | ITL mean (ms) | Decode readmissions | Chose a busy NIC | Overrode memory |
|---|---|---|---|---|---|---|
| `w=0` | 192.4 / 337.9 | 1801 / 6795 | 24.7 | 0.0 | 8.0% | 0.0% |
| `w=1` | 185.0 / 249.0 | 1800 / 7475 | 24.7 | 0.0 | 3.6% | 1.4% |
| `w=4` | 183.9 / 195.3 | 1799 / 7279 | 24.7 | 0.0 | 2.7% | 2.4% |
| `w=1000` | 183.9 / 195.3 | 1799 / 7279 | 24.7 | 0.0 | 2.7% | 2.3% |
| No contention | 183.6 / 195.4 | 1799 / 6893 | 24.7 | 0.0 | — | — |

### What the data shows

- **Contention exists but is modest.** At `w=0`, 1–8% of decisions pick a worker whose NIC is busy. Transfer p99 at `hit0` is 312–338 ms against 193–195 ms without contention.
- **A positive `w` removes most of it.** At `w≥4` the busy-NIC share falls to 0–3%, and at `hit0` 50% and 70% transfer mean and p99 match the no-contention model exactly.
- **It works mostly by breaking ties.** About 55% of decisions have several workers tied on decode blocks, and `w=0` picks among them at random. The network term overrides memory in only 0–2.5% of decisions, at about 35 extra blocks each.
- **End-to-end gains are small.** TTFT p50 does not move, because prefill dominates it (about 1.8 s at `hit0`). TTFT p99 drops 5–7% at `hit0` 50% and 70% (1918 → 1811 ms, 1954 → 1817 ms). ITL and E2E do not change, and no extra readmissions appear up to 70% load.
- **`hit90` has less contention,** because `destination_missing` transfers are smaller (72–79 ms mean).
- **At 90% load, TTFT p99 is set by queueing for decode memory** and moves in both directions across policies, for example 6795–7475 ms at `hit0`. Three seeds are not enough to read it.

### Reproduce

```bash
cd results/phase2
python3 saturation.py   # writes saturation.json; about 1 minute
python3 prelim.py       # writes prelim.json; about 2.5 minutes
python3 mechanism.py    # writes mechanism.json from the decision logs
python3 followups.py    # short outputs and NIC bandwidth; about 7 minutes
```

`common.py` holds the trace generator and runs each case through `run_hpn.sh`. A case whose `run/summary.json` exists is not rerun, so delete a case directory to rerun it. `tables.md` holds the tables above.

### Follow-ups (2026-11-06)

These follow up two questions raised during review: short outputs and NIC bandwidth. All runs use five paired seeds (1–5). **P99s here skip the first quarter of arrivals**, when prefix caches are still cold; the tables above use full-run p99s. Gain is `(w=0 − w=4) / w=0` of each seed's TTFT p99, so positive is better.

**Short outputs (64 tokens only)**

| Workload | Saturation (req/s) |
|---|---|
| `hit90` | 12 |
| `hit0` | 4 |

| Workload, load | Transfer p99, `w=0` / `w=4` / none (ms) | TTFT p99, `w=0` / `w=4` / none (ms) | TTFT p99 gain of `w=4`, median (range) |
|---|---|---|---|
| `hit90`, 50% (6.0 req/s) | 261 / 186 / 187 | 533 / 478 / 486 | +15.6% (+1.0 to +16.6) |
| `hit90`, 70% (8.4 req/s) | 291 / 192 / 189 | 560 / 481 / 491 | +15.7% (-2.0 to +25.0) |
| `hit90`, 90% (10.8 req/s) | 336 / 199 / 190 | 584 / 456 / 451 | +21.5% (+18.0 to +25.2) |
| `hit0`, 50% (2.0 req/s) | 316 / 172 / 181 | 2320 / 2280 / 2278 | +0.0% (+0.0 to +8.1) |
| `hit0`, 70% (2.8 req/s) | 328 / 172 / 185 | 3195 / 3157 / 3157 | +1.2% (+0.0 to +2.1) |
| `hit0`, 90% (3.6 req/s) | 344 / 277 / 187 | 4262 / 4258 / 4178 | -0.0% (-0.2 to +0.5) |

**NIC bandwidth (mixed outputs, rates fixed at the 25 GB/s saturation)**

| Workload, load | Bandwidth (GB/s) | Transfer p99, `w=0` / `w=4` / none (ms) | TTFT p99, `w=0` / `w=4` / none (ms) | TTFT p99 gain of `w=4`, median (range) |
|---|---|---|---|---|
| `hit90`, 70% | 25.0 | 206 / 195 / 195 | 502 / 474 / 478 | +3.2% (-0.3 to +16.2) |
| `hit90`, 70% | 16.7 | 332 / 292 / 281 | 640 / 546 / 552 | +16.3% (-1.3 to +20.7) |
| `hit90`, 70% | 12.5 | 557 / 389 / 368 | 816 / 634 / 655 | +22.7% (+11.7 to +28.0) |
| `hit90`, 90% | 25.0 | 243 / 201 / 199 | 2726 / 2037 / 1996 | +2.5% (-9.8 to +79.6) |
| `hit90`, 90% | 16.7 | 411 / 297 / 284 | 1227 / 1787 / 2733 | -113.4% (-217.7 to +75.1) |
| `hit90`, 90% | 12.5 | 578 / 394 / 371 | 3117 / 1651 / 3236 | +27.2% (+17.9 to +65.3) |
| `hit0`, 70% | 25.0 | 345 / 195 / 195 | 1961 / 1818 / 1818 | +7.0% (+6.6 to +8.7) |
| `hit0`, 70% | 16.7 | 595 / 280 / 280 | 2226 / 1901 / 1901 | +12.9% (+11.0 to +21.1) |
| `hit0`, 70% | 12.5 | 719 / 367 / 367 | 2357 / 1990 / 1990 | +14.5% (+13.5 to +19.2) |
| `hit0`, 90% | 25.0 | 340 / 205 / 195 | 5865 / 6140 / 5990 | +4.0% (-14.6 to +18.4) |
| `hit0`, 90% | 16.7 | 576 / 291 / 283 | 6280 / 5875 / 6389 | +10.1% (-26.5 to +25.2) |
| `hit0`, 90% | 12.5 | 773 / 434 / 369 | 6437 / 6631 / 6551 | +4.2% (-10.6 to +19.3) |

What this adds:

- **High cache hit with short outputs is where the network term matters most.** At `hit90` with 64-token outputs, prefill takes about 0.25 s, so the transfer is a large share of TTFT. `w=4` cuts TTFT p99 by 16–22% and matches the no-contention model. This matches section 9's prediction.
- **Without cache, short outputs gain little.** At `hit0` prefill takes about 1.8 s, which hides the transfer saving.
- **Lower NIC bandwidth gives larger gains, clearly at 70% load:** for `w=4`, 3% → 16% → 23% at `hit90` and 7% → 13% → 15% at `hit0`, going from 25 to 16.7 to 12.5 GB/s. At `hit0`, `w=4` recovers the whole no-contention bound at every bandwidth.
- **At 90% load the results cannot be read.** Seed ranges span from −218% to +80%, because queueing for decode memory dominates the tail.

The NIC check (section 4) also gained a four-transfer case: four transfers into one receive NIC take 1638.40 ms each, four times the 409.60 ms of a transfer alone, while four into separate NICs stay at 409.60 ms.

Reproduce with `python3 followups.py short` and `python3 followups.py bandwidth` in `results/phase2`; results are in `followups.json` and the tables in `followups_tables.md`. The NIC check is `results/nic_check/run.py`.

### Next steps

1. More seeds at 90% load, where TTFT p99 is noisy.
2. The same comparison under `full_prompt`.
3. Choose SLO thresholds, then compute the headline metric.
4. Decide whether the main grid uses steady-state p99s everywhere.

## 18. Final experiments (2026-12-06)

Scripts, aggregated results and the report figure are in `dynamo/benchmarks/hpn_final` (pushed in `70f1660dd9`; its README has the design and run commands). Raw runs, about 8,600 cases and 1.8 GB, are in its untracked `runs/`. The owner approved the design and three choices: steady-state p99 everywhere, saturation rate per policy as the headline instead of an SLO, and 10 seeds at 90% load.

Design: hit 0/50/90% (`h0`/`h50`/`h90`, 0/16/29 of 32 shared blocks) times outputs 64 / 400 / mixed 64+2000; loads 30-90% of each workload's w=0 saturation; policies none, w = 0, 0.25, 1, 4, 1000; both transfer modes; then bandwidth 12.5/16.7/50 GB/s and topologies 6P6D/4P8D with none/w0/w4. Full tables are in `tables.md`.

Findings (missing-blocks, 8P4D, 25 GB/s unless stated):

- Transfer p99 at w>0 falls to about the no-contention value almost everywhere.
- TTFT p99 gain depends on how much of the TTFT tail the transfer is. `h90`: +9 to +23% for 64-token outputs, rising with load. `h0`: +5 to +7% when prefill is not queueing (all loads for mixed, 30% only for 64/400). `h50`: 0 to 3%, because its TTFT tail is requests that missed the prefix cache on the prefill worker (prefill about 1,490 ms against a 900 ms median), and their transfers are not the contended ones.
- w = 0.25 to 1000 give nearly the same result, and ITL does not change. Only 0-7% of decisions have the lightest worker receiving while another NIC is idle.
- Saturation rate per policy barely changes (`h90-medium` 6.0 to 7.2, `h90-mixed` 2.2 to 2.31, the rest equal): the term improves tail latency, not capacity.
- Lower bandwidth gives larger gains (`h90-short` at 70%: +33/+28/+13/+1% at 12.5/16.7/25/50 GB/s). Fewer prefill workers per decode worker gives smaller gains (`h90-short` 70%: 8P4D +13%, 6P6D +1%, 4P8D 0%).
- Full-prompt mode matches missing-blocks for `h0` and gives larger gains for `h50`/`h90`.
- 90% load varies widely across seeds; report median and range.

Hypotheses: H1, H3 and H4 not supported, H2 no inverted U within 30-90%, H5 supported.

## Appendix A. Reproducing the performance-model numbers

Requires Python 3.11–3.13 (`requires-python` excludes 3.14). Build the wheel outside the repo.

```bash
python3.13 -m venv venv && venv/bin/pip install maturin
cd aisimulate/python/aisimulate
CARGO_TARGET_DIR=/tmp/ais_target ../../../venv/bin/maturin build --release \
  -i ../../../venv/bin/python -o /tmp/wheels
cd ../../..
# --no-deps: a plain install stalled for several minutes on the full dependency
# list (jax, vizier and others), and this query ran without them.
venv/bin/pip install --no-deps /tmp/wheels/*.whl
venv/bin/pip install numpy pandas pyarrow pyyaml pydantic packaging munch \
  psutil ijson jinja2 scipy tqdm prettytable
```

```python
from aisimulate_core.sdk import (ForwardPassPerfModelConfig as C,
                                 RustForwardPassPerfModel as M, estimate_kv_cache)

NAME = "Qwen/Qwen3-32B"
kv = estimate_kv_cache(
    NAME, "a100_sxm", "vllm", "current",
    max_num_tokens=8192, max_batch_size=32,
    memory_fraction_kind="of_total", memory_fraction_value=0.9,
    tp_size=4, worker_type="decode",
    gpu_memory_capacity_bytes_override=40 * 2**30,
    allow_hf_config_download=True,
)
print(kv["kv_size_per_token_bytes"], kv["total_kv_size_tokens"], kv["memory_breakdown"])

def model(role):
    return M.best_available(C(
        model=NAME, system="a100_sxm", backend="vllm", backend_version="current",
        worker_type=role, tp=4, estimation_mode="op_level", fallback_policy="deny",
    ))

prefill, decode = model("prefill"), model("decode")

def prefill_ms(tokens, hit):
    new = max(1, int(tokens * (1 - hit)))
    return prefill.estimate_forward_pass_time_ms({"scheduled_requests": {
        "num_prefill_requests": 1,
        "sum_prefill_tokens": new,
        "sum_prefill_kv_tokens": tokens - new,
    }})

def decode_step_ms(batch, context):
    return decode.estimate_forward_pass_time_ms({"scheduled_requests": {
        "num_decode_requests": batch,
        "sum_decode_kv_tokens": batch * context,
    }})
```

Three API behaviors you will otherwise rediscover:

- `backend_version` on `a100_sxm` must be `"current"` (0.14.0). `0.22.0` is rejected even though the support matrix lists it.
- `estimation_mode="auto"` can fail on `static_phase_latency`. Use `"op_level"`.
- vLLM requires `memory_fraction_kind="of_total"`.

The section 9 table uses a per-worker resident count of `min(256, max(1, capacity // (prompt + output)))`, with decode context at `prompt + output / 2`. The 256 is our own bound, not a config value.
