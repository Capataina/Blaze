# blaze-bench — the measurement rig, and blaze-core's first consumer

The rig that answered the v1 gate, and then survived it. It was written as a throwaway experiment to decide whether Blaze exists; the gate passed, and the rig became the thing that drives `blaze-core` against real hardware and checks the planner still agrees with what v1 measured by hand.

**It is deliberately thin.** Everything that decides anything — enumeration, the confirm gate, the measurement protocol, the equivalence check, selection — lives in `blaze-core`. This crate owns the architectures under test, the terminal presentation, and the comparison branches, so that adding an architecture cannot get the measurement wrong. That claim was tested on 2026-08-24: two new architectures landed as a network file, an adapter arm and an enum variant each, and touched no measurement code at all.

The measurement protocol is still the one thing that must not drift, because numbers taken under a different protocol cannot be compared with numbers taken under this one. **It no longer lives here.** It is `blaze-core/src/measure_candidate_plans.rs` (how a sample is taken) and `blaze-core/src/summarise_timing_samples.rs` (what a set of samples means).

## The map

```
blaze-bench/
├─ CLAUDE.md                        this file
├─ Cargo.toml                       path deps on vendor/burn-blaze — the PATCHED checkout,
│                                   not burn-stock. `test-util` on burn-fusion exposes
│                                   FusionInspector; optional `mnist` feature for the
│                                   equivalence check, off by default
└─ src/
   ├─ main.rs                       the four branches and the whole env-var surface. Reads
   │                                config and budget from the environment, builds one
   │                                workload, hands it to blaze-core. Also owns `forced`
   │                                mode, the single fixed-plan arm branch 1 drives
   ├─ construct_bench_workloads.rs  turning an architecture choice into something
   │                                blaze-core can drive: one adapter per architecture,
   │                                `WorkloadConfig`, and the fixed WEIGHT_SEED
   ├─ run_workload_through_burn.rs  the ONLY place in this crate that touches Burn's
   │                                `blaze_plan_control`. Applies a candidate, bumps the
   │                                plan generation, runs, syncs, reports what fused
   ├─ render_terminal_output.rs     terminal presentation, treated as a deliverable
   ├─ comparisons/                  the three benchmark branches — see its own CLAUDE.md
   │  ├─ CLAUDE.md
   │  ├─ mod.rs
   │  ├─ explore_adaptive_selection.rs
   │  └─ observe_adaptive_runtime.rs
   └─ networks/                     the architectures under test — see its own CLAUDE.md
      ├─ CLAUDE.md
      ├─ mod.rs
      ├─ attention/
      ├─ convolutional/
      ├─ elementwise/
      ├─ group_norm/          built 2026-08-24, NOT yet classified
      ├─ mlp/
      └─ squeeze_excitation/  built 2026-08-24, NOT yet classified
```

## Five branches, selected by `BLAZE_BRANCH`

```
selection   default. The planner across the four CLASSIFIED architectures,
            checked against the four conclusions v1 measured by hand
single      the planner on one architecture (BLAZE_NETWORK)
forced      one fixed plan, timed, planner switched off. The arm branch 1 drives
adaptive    the live-loop observer: planner on, ordinary loop, watch what it decides
smoke       does this architecture run, and are its outputs numbers? No planner,
            no timing — added 2026-08-24 as the gate a new network passes before
            it is allowed near a measurement
```

**`smoke` exists because timing does not check correctness.** A forward pass returning nothing but NaN produces a respectable median and a tight band, and every other branch here would report it as healthy. The smoke branch reads the output back to the host, inspects every value, and exits non-zero naming the first offender — which is the only cheap way to tell a new network apart from a broken one. Its wall-clock numbers are not measurements and must never be quoted as such.

`selection` deliberately covers four architectures rather than six: it reproduces conclusions v1 measured by hand, and only four have been measured. An unclassified architecture appearing there would assert a result nobody has taken.

`adaptive` only engages the planner if `burn.toml` carries `planner = "adaptive"` under `[fusion]`; without it the loop still runs, on Burn's own plan, and the binary says so rather than silently reporting a static run as an adaptive one.

`comparisons/CLAUDE.md` maps these onto the three comparison branches and their driver scripts.

**Resolved 2026-08-24.** `main.rs`'s module doc used to list a fifth branch, `probe` ("can a plan be switched inside one process?"), that no match arm implemented — the probe question was answered by `d606c7d` and the branch became `adaptive`. The doc block was being rewritten anyway to add `smoke`, so the stale entry was corrected in the same change rather than left as a known lie in a list that was already being edited.

## What is process-global, what is not, and why comparisons still cross processes

Three separate facts that used to be collapsed into one, and collapsing them is what made this section wrong for a day:

```
still true    Burn's configuration is a process-global singleton. `BurnConfig::set`
              panics on a second call and `config()` caches thread-locally on first
              read, so burn.toml settings cannot be changed inside a run

NO LONGER     "therefore a fusion plan cannot be switched inside one process".
TRUE          It can. Plan controls are atomics in the patched fusion crate, and a
              plan GENERATION COUNTER makes Burn re-explore instead of serving its
              cached plan. Verified three ways in d606c7d: alternating in-process
              phases measured 43.233 / 41.642 / 43.209 / 41.632 ms, a −3.66% gap
              matching the −3.82% cross-process gap, with accepted merges rising
              from 21 to 51 across four phases — re-exploration, not noise

still true    branches 1 and 2 still run across processes, for a DIFFERENT reason:
for 1 and 2   stock and patched Burn are two vendor checkouts, and the path
              dependency is fixed at compile time. Two binaries, alternated by
              the driver script
```

A plan is applied through `run_workload_through_burn::apply` — `set_veto_mask` / `set_fusion_disabled`, then `bump_plan_generation`. Setting the control without the bump is the failure d606c7d fixed: Burn keeps serving the plan it cached the first time it saw the graph, and every candidate looks identical while the run appears to succeed.

## The environment surface

Read by **this crate** (`main.rs`), defaults from `WorkloadConfig::default` and `SelectionBudget::default` (`blaze-core/src/lib.rs:153`):

| Variable | Default | What it moves |
|---|---|---|
| `BLAZE_BRANCH` | `selection` | which of the five branches runs |
| `BLAZE_NETWORK` | `attention` | architecture for `single` / `forced` / `adaptive` / `smoke` — `mlp`, `chain`, `attention`, `cnn`, `se`, `gn` (aliases in `networks/mod.rs`). The rejection message derives this list from `Architecture::all()` rather than restating it |
| `BLAZE_PLAN` | `full` | `forced` only: `full` or `none`/`unfused` |
| `BLAZE_STEPS` | 400 | steps in the observed loop (`adaptive`); forward passes before readback (`smoke`, default 20) |
| `BLAZE_QUIET` | unset | suppress the pretty output |
| `BLAZE_BATCH` | 256 | batch size |
| `BLAZE_WIDTH` | 1024 | model width |
| `BLAZE_DEPTH` | 8 | depth (residual blocks / chain length / conv layers) |
| `BLAZE_EXPANSION` | 4 | feed-forward expansion ratio |
| `BLAZE_SEQ` | 256 | sequence length (attention) |
| `BLAZE_CHANNELS` | 32 | channel count (CNN, SE, GroupNorm) |
| `BLAZE_SE_REDUCTION` | 4 | SE only: squeeze ratio — the bottleneck is `channels × expansion / reduction` |
| `BLAZE_GROUPS` | 8 | GroupNorm only: normalisation groups. Must divide `BLAZE_CHANNELS` evenly or the run panics with both values named |
| `BLAZE_WARMUP_MS` | 300 | target warm-up **duration**, converted to a count by a pilot |
| `BLAZE_MEASURE_MS` | 400 | target measurement duration, likewise |
| `BLAZE_MIN_WARMUP` | 3 | floor on warm-up iterations |
| `BLAZE_MIN_SAMPLES` | 8 | floor on samples |
| `BLAZE_MAX_SAMPLES` | 400 | ceiling on samples |
| `BLAZE_ROUNDS` | 3 | interleaved rounds |
| `BLAZE_RTOL` | 1e-4 | relative tolerance for the equivalence check |
| `CUBECL_AUTOTUNE_LEVEL` | unset | CubeCL's own; `full` disables shape bucketing |

**The sample counts are durations, not iteration counts, and that is the point.** Twelve warm-up iterations and fifteen samples were arbitrary in a way that mattered: a 0.2 ms workload and a 120 ms one got wildly different statistical power and wall-clock, so a sweep across architectures was not comparable to itself. A pilot iteration converts the durations per workload, with floors and a ceiling. The pilot is timed on the baseline rather than per candidate — per-candidate pilots would grant fewer samples to whichever plan is slower, biasing towards whoever is already winning.

Read by the **patched Burn**, not by this crate (`patches/burn.patch`), and set by driver scripts or by hand:

| Variable | What it moves |
|---|---|
| `BLAZE_VETO_BOUNDARIES` | the list of merge boundaries to refuse — the merge axis |
| `BLAZE_VETO_MASK` | the same, as a bitmask; what `apply` sets programmatically |
| `BLAZE_MAX_OPS_PER_KERNEL` | closes a fuser after N accepted ops — the **second** axis |
| `BLAZE_LOG_MERGES` | announces every *accepted* merge, so the real decision set is enumerated rather than guessed |
| `BLAZE_VETO_STRIDE`, `BLAZE_VETO_PHASE` | **present but deprecated.** The stride sweep was built, measured and discredited (`384be95`): it vetoed on `position % stride == phase` while the real boundaries are a handful of tiny positions, so five "different plans" were the same plan and its four ~1.2% wins were artefacts. The code still parses and honours them; do not sweep with them |

`BLAZE_MERGE` is not an input — it is the prefix of the line `BLAZE_LOG_MERGES` prints.

Everything unset must be bit-identical to stock Burn. That invariant is priced, not assumed: with the same plan forced in both builds and adaptive off, patch overhead measured 0.00% and 0.01% against bands of 1.57% and 0.07% (`9ab838d`), superseding the earlier and far looser ±1.67% check.

## Traps, every one of which actually bit

- **Timing a dispatch measures the enqueue, not the work.** This one has now bitten twice, one layer apart. First as the original rule: closing a timer without a device sync times how fast Rust enqueues. Then again in the runtime planner, which timed intervals between *dispatched strategies* — also asynchronous, so the quantity simply was not in the data and no sample count could recover it. The hook moved to `FusionBackend::sync`, which blocks until the device is finished and is the closest thing Burn has to a step boundary (`a524711`).
- **`flush` and `sync` are both required, and neither is sufficient.** Burn's fusion backend *buffers* operations to build optimisations, so without `flush` the work may not be dispatched; GPU execution is async, so without `sync` it may be in flight.
- **Two binaries with no shared constant do not fail, they flatter.** The adaptive loop ran one forward pass per step against the stock arm's five, and branch 2 reported Blaze winning by 77.8% — which is roughly 1 − 1/5. It does not present as an error, it presents as a spectacular success. `PASSES_PER_STEP` and `PASSES_PER_ITERATION` must agree with `blaze-baseline`'s copy, and the comparison script now flags any gap beyond 2.5×.
- **A "different plan" is often the same plan.** On the original five-operation MLP, `max_blocks = 1` produced a byte-identical partition to the default — same `score=410, 3 ops`. Timing them would have produced a confident number about nothing. This is now mechanically enforced: `blaze-core/src/confirm_plan_changed.rs` refuses to time two plans until it has proved they differ.
- **Logging inside the timed region destroys the measurement.** Turning Burn's fusion logger on to stdout moved the median from 0.4886 ms to 0.6828 ms and took the band from 8.5% to 22.5%. Plan readback and timing stay separate operations, which is why `observe_plan` runs its own recorded pass rather than being folded into the timed loop.
- **Min/max is not a usable noise band.** With a few dozen samples the extremes are unstable: one run reported ±8.5% peak-to-peak against an interquartile spread of 1.5%. `robust_band_pct` uses p5–p95 for exactly this reason. Note the division of labour since `5f62693`: the robust band is what gets *reported*, but what *decides* is the standard error of the mean difference — the decision compares means of ~30 intervals, whose uncertainty is about √n tighter than the raw spread.
- **A workload too small to have a plan space cannot answer the question**, and looks fine while failing. See `networks/CLAUDE.md`.
- **The shell redirect opens before the script's `mkdir` runs.** A driver script that creates its own output directory still fails if you redirect into that directory on the same command line.

## Current state — 2026-08-24

Version 0.2.1. Builds and runs on Apple M5 / Metal against `vendor/burn-blaze` (Burn `0.22.0-pre.2` @ `2c06be35` + the Blaze patch).

All five branches run. Branch 3 is the rig-local validation that matters: driving `blaze-core` across the four architectures, **all four of v1's hand-measured conclusions reproduce through the planner** (`979e021`) — which is simultaneously evidence the planner works and evidence the hand runs were right, since a disagreement would have implicated one of them.

**The result numbers themselves live in the root `CLAUDE.md`'s decision record, which owns them.** They are not restated here: a second copy is a liability, because the next correction lands in one and silently falsifies the other. What is local to this rig is the above — how it runs, what it measures, and what it enforces.

## Planned work

- **Classify `se` and `gn`.** Both were built and smoke-tested on 2026-08-24 and neither has been measured, so the 4/4/4 matrix's *intermediate* row still has one member. The runs were deliberately not taken in the build session, to keep GPU timings clean. Pass explicit shapes rather than accepting the defaults — `networks/CLAUDE.md` carries the reason and the numbers — and add each to `known_conclusions()` only *after* it has a measured category, never before.
- **The mlp unfused-rate anomaly, parked rather than claimed.** Blaze's settled unfused rate on mlp1025 (~85 ms/step marginal) looks *faster* than stock's `max_explorations=0` path (97.7 ms flat), possibly the hard-disable avoiding config-path overhead. Needs alternating runs before it is anything. Reopens the moment a branch-2 mlp number is quoted anywhere, because the arms may not be measuring the same thing.
- **Structured per-iteration records.** Still not shipped, and now partly superseded: `forced` emits one `RESULT` line and `adaptive` one `TOTAL` line, which is all the driver scripts consume. What is missing is per-iteration output for distribution analysis after the fact — worth doing only when a claim needs the shape of a distribution rather than its median.

Struck, because they landed:

```
✓ patch merge_two to refuse merges at a chosen boundary     384be95 — plus the
                                                            ops-per-kernel axis,
                                                            which turned out to
                                                            be a second axis
✓ move the control off env vars to a process-global atomic  384be95 + d606c7d,
  so plans can switch inside one process                    generation counter
✓ CNN and reduction networks                                the four architecture
                                                            subfolders under networks/
```

## Place in the whole

```
blaze-core        ◀── this crate consumes it. All the deciding lives there
blaze-burn        ◀── the adapter; `adaptive` mode observes its runtime planner
blaze-baseline    ── the stock arm. Shares this crate's networks/ BY SOURCE via
                     #[path], so the operation graph is identical by construction
vendor/burn-blaze ── the patched checkout this crate's path deps resolve against
scripts/          ── the driver scripts for branches 1 and 2; see comparisons/CLAUDE.md
```

`crates/CLAUDE.md` owns the boundary between the four crates and the workspace mechanics that keep `blaze-baseline` out of the workspace. The root `CLAUDE.md` owns every result number and the project's decision record.
