<!-- SPDX-License-Identifier: Apache-2.0 -->

# Network-aware decode routing: final experiments

Simulated experiments for the CS598HPN final report. Each case replays a
1,000-request Poisson trace through `hpn_replay` with live AISimulate timing
(Qwen3-32B, A100, vLLM, TP=4; see `lib/mocker/examples/hpn_calibration`) and
compares Dynamo's decode routing with and without the transfer-load term.

## Layout

| File | Contents |
|---|---|
| `common.py` | Workloads, per-case config, per-run metrics, saturation rule |
| `experiments.py` | The five stages below; skips cases that already ran |
| `analyze.py` | Writes `results.json` and `tables.md` from per-run metrics |
| `figures.py` | Writes `figures/gain.pdf` |
| `saturation.json` | w=0 saturation sweep per workload and topology |
| `headline.json` | Saturation sweep per routing policy |
| `results.json`, `tables.md` | Aggregated results |

Raw runs go to `runs/` (about 1.8 GB, not tracked). Replays are deterministic,
so rerunning the scripts reproduces them.

## Design

- Workloads: shared prefix of 0, 16 or 29 of 32 prompt blocks (`h0`, `h50`,
  `h90`) times outputs of 64, 400 or half 64 / half 2000 tokens. Prompts are
  16,384 tokens.
- Saturation: highest rate below the first unstable one at w=0, seed 1. A rate
  is stable when the median TTFT of the last quarter of arrivals is at most
  twice that of the second quarter, and the middle-half median is at most twice
  that at the lowest rate.
- Main grid (8P4D, 25 GB/s): loads of 30/50/70/90% of saturation, policies
  `none` (no contention), w = 0, 0.25, 1, 4, 1000, both transfer modes; seeds
  1-5, and 1-10 at 90% load.
- Sensitivity (missing-blocks mode, `none`/w0/w4, loads 50/70/90%): NIC
  bandwidth 12.5, 16.7 and 50 GB/s; topologies 6P6D and 4P8D, each with its own
  saturation rate.
- Metrics skip the first quarter of arrivals, when prefix caches are cold.
  Gain is `(w0 - policy) / w0` of each seed's TTFT p99.

## Run

From this directory, with the prerequisites of `run_hpn.sh` installed and
AISimulate checked out next to this Dynamo checkout:

```bash
python3 experiments.py            # all stages, about one hour on 8 cores
python3 analyze.py
uv run --no-project --with matplotlib python3 figures.py
```
