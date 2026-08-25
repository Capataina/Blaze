# results/ — the raw measurement record

**This folder is evidence, not analysis.** Every file here is the full-resolution output of a measurement run, kept exactly as the binary emitted it. The *conclusions* drawn from these traces live in the commit bodies that cite them and in the folder memories that carry the classification tables. Nothing here interprets anything, and nothing here should be edited to agree with a later conclusion — when a trace and a summary disagree, the trace wins and the summary is what gets corrected.

That boundary is the whole reason the folder exists. This project's own rule is that every number carries its provenance — which machine, which Burn revision, how many samples, against what noise band — and a prose summary cannot carry that for long. A committed trace can, permanently, and it can be re-read by someone who does not trust the summary.

`results/` first held content on 2026-08-25 (commits `12311d9` and `cc5d22f`). Before that the root memory correctly said it did not exist, because nothing had produced content for it.

---

## The map

```
results/
├─ real-workloads-2026-08-25/   PHASE A — the 27-run protocol. Three architectures
│  │                            (cnn, mlp, attention) x three arms (stock_full,
│  │                            stock_none, blaze_adaptive) x three repeats, 60 s
│  │                            windows, arm order alternated against thermal drift.
│  │                            7.0 MB
│  ├─ <arch>-<arm>-r<n>.jsonl   27 traces, one per run. Header line, one line per
│  │                            recorded step, summary line
│  ├─ raw.txt                   the orchestrator's own condensed table of the 27
│  └─ stderr.log                empty, and that is the result — no arm errored
└─ night-block-2026-08-25/      PHASES B-E — the class hunt: training-regime class
   │                            screens, both ops-per-kernel cap sweeps, and rounds
   │                            2, 3 and 4. 11 MB
   ├─ screen-<cell>-<arm>-r<n>.jsonl
   │                            the training-regime class screens: mlp@2049,
   │                            attn@257, attn@384, stock pairs only
   ├─ attn257-*.jsonl           round 2 (three-arm attn257; the blaze runs hit the
   │                            fee cap) and round 3 (`-longfee-`, the same cell with
   │                            BLAZE_TRAIN_MAX_FEE_STEPS/_SECONDS raised)
   ├─ opscap-*.jsonl            the attention ops-per-kernel sweep, cap in the name
   ├─ mlpcap-*.jsonl            the mlp ops-per-kernel sweep
   ├─ cap4r-*.jsonl             round 2's cap-4 refinement — three alternated pairs
   │                            that separated WITHOUT overlap. The cleaner cap-axis
   │                            evidence of the two
   ├─ cap4c-*.jsonl             round 3's cap-4 kill-or-confirm at 90 s windows.
   │                            THERMALLY CONTAMINATED mid-run — rates jumped ~15%
   │                            for reference and cap alike — and recorded as
   │                            INCONCLUSIVE. Do not quote it; use cap4r
   ├─ r4-<cell>-<arm>-r<n>.jsonl
   │                            round 4: attention@258 and mlp@1026
   ├─ orchestrator.log          phase-by-phase timing for the whole night, including
   │                            the dataset byte-count verification that runs before
   │                            any binary starts
   ├─ round2.log / round3.log / round4.log
   │                            per-round progress, one timestamped line per run
   ├─ *-raw.txt                 each block's condensed table, as the orchestrator
   │                            printed it
   ├─ arguments-ledger-snapshot.md
   │                            NOT a trace. A dated snapshot of the running
   │                            "arguments for Blaze" ledger, kept per the owner's
   │                            2026-08-25 goal-setting instruction, in three tiers:
   │                            PROVEN (measured, in the record), NEW TONIGHT,
   │                            CANDIDATE. Each entry carries its receipt. It is a
   │                            SNAPSHOT — the live version is the project's own
   │                            memory and commit record, and this copy is frozen
   └─ stderr.log                empty
```

---

## The trace format, and the two lines that matter

Each `.jsonl` file is one run. The first line is a `header`, the last is a `summary`, and everything between is per-step data at full resolution — deliberately not pre-averaged, because a mean cannot be un-averaged and the forecast's uncertainty envelope is the measured wobble.

The header pins the run to a world:

```json
{"kind": "header", "architecture": "cnn", "dataset": "mnist", "arm": "blaze_adaptive",
 "repeat": 1, "smoke": false,
 "shape": "cnn on MNIST · [64x1x28x28] -> (conv3x3 -> relu -> pool2) x2 @ 32ch -> 10",
 "learning_rate": 0.0001, "seed": "0xb1a2e5eed",
 "run_shape": "settle then a 60 s window", "burn": "0.22.0-pre.2 @ 2c06be35"}
```

The summary carries the verdict and the fields that decide whether it is quotable:

| Field | Why it decides |
|---|---|
| `fee_seconds` / `fee_is_lower_bound` | the one-off selection cost. **`true` means the wait hit its cap before settling**, so the fee is a floor and the "window" that follows may be measuring rotating candidates rather than one plan |
| `settle_step` | `none` means the planner never settled — read `decision` before using anything else |
| `window_median_ms`, `window_band_pct` | the rate and its noise band. A difference smaller than the band is unmeasured, not small |
| `first_100_mean_ms`, `last_100_mean_ms`, `drift_slices_overlap` | thermal drift within the window. **`drift_slices_overlap: true` means the two slices share samples**, so their agreement is arithmetic rather than evidence |
| `merge_boundaries` | the size of the discovered plan space |
| `veto_mask_in_force`, `veto_boundaries_in_force`, `ops_per_kernel_cap` | what was actually in force, sourced from the workload rather than echoed from the request |
| `decision`, `equivalence` | the planner's verdict in words, and the equivalence gate's |

**`equivalence` has three readings and they are not interchangeable.** `VERIFIED` means bit-identical *and* the two probes were observed to dispatch differently, so the comparison was genuinely between two plans. `INCONCLUSIVE` means bit-identical but both probes dispatched identically — the plans were never observed to differ, so the agreement says nothing. A gate that agrees with itself agrees always, which is why the distinction is recorded rather than folded into a pass.

---

## What the 27-run protocol actually returned

Read off the nine `blaze_adaptive` summaries directly, 2026-08-25. This is the ground truth for any claim about the training regime, and it is more mixed than "the planner keeps Burn's plan on all three":

```
arch       repeat  settle   fee(s)   median(ms)  band   merges  verdict
attention    1      3612    172.01     32.548    0.64%    99    kept the framework's plan
attention    2      3552    169.05     32.502    0.76%    99    kept the framework's plan
attention    3      3612    170.74     32.328    0.68%    99    kept the framework's plan
cnn          1      1472     21.91     12.725    4.95%    16    CHOSE INTERMEDIATE — equivalence
                                                                INCONCLUSIVE (probes dispatched
                                                                identically)
cnn          2       647      9.74     12.532    4.12%    16    kept the framework's plan
cnn          3       707     10.33     12.306    3.30%    16    kept the framework's plan
mlp          1      1932    213.30    105.710    0.66%    51    kept the framework's plan
mlp          2      1932    215.58    106.166    0.79%    51    kept the framework's plan
mlp          3      none    240.09    106.427   12.20%    51    NEVER SETTLED — hit the 240 s cap
                                                                mid-Sampling; the 12.20% band is
                                                                rotating candidates, not a rate
```

Three things in that table are worth carrying forward, and none is visible in a prose summary:

**The CNN is not stable across repeats.** It chose an intermediate once and kept the framework's plan twice, on identical configuration. That is the round-order effect already on record — greedy rounds are seeded by whichever single cut wins its round, and where several are worth roughly nothing, noise decides the order. It is a reason the bench stays ground truth for the write-up.

**mlp r3 is the run that motivated the env-overridable caps.** It hit the 240-second ceiling before settling, and its window band of 12.20% against its siblings' 0.66% and 0.79% is the signature: those are rotating candidates being measured as though one plan were running. `fee_is_lower_bound` is the field that says so. `BLAZE_TRAIN_MAX_FEE_STEPS` and `BLAZE_TRAIN_MAX_FEE_SECONDS` exist because of this run (`45c2cdd`).

**The attention fee sits just inside its own cap** — 3,552 to 3,612 steps against a 4,000-step default. Comfortable by a whisker on this cell and not on its neighbour at width 257, which is exactly why the caps became a per-run decision the trace records rather than a global loosening.

---

## Traps

- **A `.jsonl` whose summary carries `fee_is_lower_bound: true` has no quotable window.** The planner was still rotating candidates when the measurement window opened, so the band describes the rotation rather than a plan's rate. mlp r3 above is the worked example, at 12.20% against a 0.7% sibling. **The direction of the bias, when such a window is read anyway, is against adaptive**: a window containing search steps includes candidates slower than the settled plan, so the mixed median reads slower than the settled rate. Measured directly on moe, 2026-08-25: the capped round-6 run's mixed window read 124.4 ms where round 7's clean settled windows read 122.6/123.2 ms with 2.1-2.2% bands — the mixed figure under-sold the settled one by ~1%.
- **`drift_slices_overlap: true` makes the drift check meaningless**, not merely weak. Below 200 window steps the first-100 and last-100 slices share samples and can come out byte-identical, which reads as perfect stability and is arithmetic.
- **`cap4c-*` is thermally contaminated and `cap4r-*` is not.** They differ by one character in the prefix and by their entire evidential value. Round 3's confirmation block saw rates jump ~15% for reference and cap alike mid-run; round 2's refinement produced three alternated pairs that separated without overlap.
- **`equivalence: INCONCLUSIVE` is not a pass.** It is bit-identical agreement between two probes that were never shown to have run different plans. Quoting it as verification repeats the exact defect `dff6f32` was written to close.
- **A cut position in a training trace is a STREAM position and does not map onto the forward-only ones.** The same graph discovers an order of magnitude more boundaries under a backward pass — attention goes from 5–8 to 99 — so bit *n* of a forward-only mask does not select the decision it selected there. A forced plan under autodiff is an exploration tool, never a replay of a forward-only winner.
- **These directories are append-only in spirit.** Re-running a block writes a new dated directory; it never overwrites an old one. A trace that has been cited by a commit body is part of that commit's evidence and outlives whatever superseded its conclusion.

---

## Source authority

Within this folder the `.jsonl` traces win over the `-raw.txt` tables and the `.log` files, because the tables are the orchestrator's rendering of the traces and the logs record what was attempted rather than what was measured. `arguments-ledger-snapshot.md` is the weakest source here by design — it is a dated snapshot of an argument, and where it disagrees with a trace the trace is right.

Outside this folder, the analysis lives in `crates/blaze-bench/CLAUDE.md` (the classification tables), `crates/blaze-bench/src/training/CLAUDE.md` (the training regime), and the commit bodies of `12311d9` and `cc5d22f`. Those cite this folder; this folder cites nothing.

---

## Gaps and planned work

- **No `.gitignore` policy is written for this folder yet.** It holds 18 MB across two blocks and grows by roughly 7–11 MB per measurement night. Nothing has decided whether traces are kept indefinitely, pruned to summaries after a result is published, or moved out of git entirely. That decision wants making before it is forced by repository size, and it is the owner's rather than a sweep's.
- **The night block's orchestration was never committed** — `orchestrator.log` is here, the script that wrote it is not, so this block is not reproducible from the repository alone. **`scripts/CLAUDE.md` owns that gap and carries its evidence**; it is named here only because a reader arriving at these traces will ask where they came from.

## Place in the whole

This folder is downstream of everything and upstream of the write-up. `crates/blaze-bench` produces the traces, `scripts/` drives the blocks that produce them, and the write-up — the project's actual deliverable — is what will cite them. The root `CLAUDE.md` carries the project's state; this folder carries the receipts behind it.
