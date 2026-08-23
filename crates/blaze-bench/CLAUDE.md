# blaze-bench — the v1 feasibility rig

The throwaway experiment that decides whether Blaze exists. It answers exactly one question and is not the product:

> On this machine, does an alternative fusion plan ever beat the plan Burn picks, by more than the measurement noise?

Everything here is expected to be rewritten or deleted once that question is answered. **One thing is deliberately not throwaway: the measurement protocol in `measure_execution_timing.rs`.** Numbers taken under a different protocol cannot be compared with numbers taken under this one, so the protocol stays still while the rest moves.

## The map

```
blaze-bench/
├─ CLAUDE.md                        this file
├─ Cargo.toml                       path deps on vendor/burn-stock; `test-util` on
│                                   burn-fusion is what exposes FusionInspector.
│                                   Optional `mnist` feature for the equivalence check
└─ src/
   ├─ main.rs                       orchestration and the three run modes; owns the
   │                                env-var surface the driver scripts speak
   ├─ networks/                     the architectures under test — see its own CLAUDE.md
   │  ├─ CLAUDE.md
   │  ├─ mod.rs
   │  └─ define_multi_layer_perceptron.rs
   ├─ measure_execution_timing.rs   HOW a sample is taken: flush, sync, warm up,
   │                                interleave. The part that must not drift
   ├─ summarise_timing_samples.rs   WHAT a set of samples means: median, bands,
   │                                and whether a gap counts as a result
   ├─ verify_numerical_equivalence.rs  proving a faster plan computes the same thing
   └─ render_terminal_output.rs     terminal presentation, treated as a deliverable
```

## Three modes, and why they are separate processes

```
BLAZE_MODE=measure   default. All log sinks shut. Times the workload
BLAZE_MODE=inspect   fusion logger on, reports the plan, times NOTHING
BLAZE_MODE=verify    fingerprints the output so plans can be compared for sameness
```

**Burn's configuration is a process-global singleton.** `BurnConfig::set` panics on a second call and `config()` caches thread-locally on first read, so a fusion plan cannot be switched inside one process. Every plan comparison is therefore across processes, with the alternation living in the driver script rather than in the binary.

## The environment surface

| Variable | Default | What it moves |
|---|---|---|
| `BLAZE_MODE` | `measure` | which of the three modes runs |
| `BLAZE_LABEL` | `default` | the label on the `RESULT` line |
| `BLAZE_QUIET` | unset | suppress the pretty output, emit only `RESULT` |
| `BLAZE_SAMPLES` | 40 | timed samples kept |
| `BLAZE_WARMUP` | 20 | iterations discarded first |
| `BLAZE_BATCH` | 256 | batch size |
| `BLAZE_WIDTH` | 1024 | model width |
| `BLAZE_DEPTH` | 8 | residual blocks |
| `BLAZE_EXPANSION` | 4 | feed-forward expansion ratio |
| `CUBECL_AUTOTUNE_LEVEL` | unset | CubeCL's own; `full` disables shape bucketing |

The fusion plan itself is **not** an environment variable — it comes from `burn.toml` in the working directory, which the driver scripts rewrite between runs.

## Traps, every one of which actually bit

- **Logging inside the timed region destroys the measurement.** Turning Burn's fusion logger on to stdout moved the median from 0.4886 ms to 0.6828 ms and took the noise band from 8.5% to 22.5%. Plan readback and timing must be separate runs. This is why `inspect` exists as a mode rather than a flag on `measure`.
- **`flush` and `sync` are both required, and neither is sufficient.** Burn's fusion backend *buffers* operations to build optimisations, so without `flush` the work may not be dispatched; GPU execution is async, so without `sync` it may be in flight. Timing without both measures Rust's enqueue speed, roughly a thousand times faster than the work.
- **A "different plan" is often the same plan.** On the original five-operation MLP, `max_blocks = 1` produced a byte-identical partition to the default — same `score=410, 3 ops`. Timing them would have produced a confident number about nothing. **Confirm the plan changed before timing it**, via `inspect` mode or a timing difference far outside the band.
- **Min/max is not a usable noise band.** With a few dozen samples the extremes are unstable: one run reported ±8.5% peak-to-peak against an interquartile spread of 1.5%. A threshold that swings 5x on re-measurement cannot gate a decision. `robust_band_pct` uses p5–p95 for exactly this reason.
- **A workload too small to have a plan space cannot answer the question.** See `networks/CLAUDE.md` — the first MLP was five operations, matmul-dominated, and capped the recoverable headroom at ~1%.
- **The shell redirect opens before the script's `mkdir` runs.** A driver script that creates its own output directory still fails if you redirect into that directory on the same command line.

## Current state — 2026-08-23

Builds and runs on Apple M5, Metal, Burn `0.22.0-pre.2` @ `2c06be35`.

Measured on the residual MLP (depth 8, width 1024, batch 256, expansion 4), median of round-medians across 8 alternating rounds:

```
plan          median      vs burn_pick
blocks2      77.540 ms      -0.42%   inside band
blocks1      77.551 ms      -0.41%   inside band
blocks10     77.652 ms      -0.28%   inside band
burn_pick    77.867 ms      baseline
blocks3      79.281 ms      +1.82%
blocks20     81.130 ms      +4.19%
unfused      83.123 ms      +6.75%
```

Robust band ±0.22% within a run, ±0.5–0.7% across rounds. Fusion is worth 6.75% on this network and shape. **No config-reachable plan beat Burn's pick past the band on this shape.**

Separately, on the earlier five-operation MLP, `unfused` beat Burn's fused pick by **21.5%** at batch 1024 × width 512 — reproduced twice, against a 1.3% band, and confirmed not to be an autotune artefact (identical at `CUBECL_AUTOTUNE_LEVEL=full`).

## What the config levers can and cannot reach

This is the limitation that decides what happens next.

```
reachable from burn.toml, no patch
├─ max_explorations = 0    everything unfused — the P0 endpoint
├─ max_explorations = 1,3  a mostly-unfused mixture
└─ max_blocks = N          COARSER exploration, not a different cut

NOT reachable without patching Burn
└─ a genuinely different partition of the same graph — "fuse A and B but
   not C", which is the entire middle of the plan space and the thing the
   project is actually about
```

`merge_blocks` in `burn-fusion/src/search/merging.rs` is greedy and deterministic: it merges everything it legally can. Making it refuse at a chosen boundary is the patch that reaches the middle. The requirement on that patch: **with the control unset, behaviour must be bit-identical to stock**, so "what Burn picks today" is a real arm in the same experiment rather than a remembered number.

## Planned work

- Patch `merge_two` / block formation to refuse merges at a selected boundary, exposing genuinely intermediate partitions.
- Wire the patched control to a process-global atomic rather than an env var, so plans can eventually be switched *within* one process and interleaved properly.
- `define_convolutional_network.rs` and `define_reduction_block.rs`, only if the MLP stays inconclusive.
- Per-iteration structured records — deliberately deferred; a ~20-line change once the gate is answered, and worthless before it.
