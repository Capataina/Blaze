# results/ — the raw measurement record

**This folder is evidence first, and since 2026-08-25 it carries two derived artefacts beside the evidence.** Most files here are the full-resolution output of a measurement run, kept exactly as the binary emitted it. The *conclusions* drawn from them live in the commit bodies that cite them and in the folder memories that carry the classification tables. Nothing here should be edited to agree with a later conclusion — when a trace and a summary disagree, the trace wins and the summary is what gets corrected.

The earlier version of this paragraph said "nothing here interprets anything", and that stopped being true when `all-runs-rollup.csv` and `takeover-claims.md` landed. Both are derived, and the ranking between the three tiers is what keeps the boundary honest:

```
tier          artefact                  what it is                          trust
─────────────────────────────────────────────────────────────────────────────────
evidence      *.jsonl traces            what the binary emitted              highest
transcription all-runs-rollup.csv       one row per trace summary, NO         high — it is
                                        aggregation, regenerable from        mechanically
                                        scripts/rebuild-results-rollup.py    derived
analysis      takeover-claims.md        headline arithmetic over the         lowest — it
                                        rollup's medians, method stated      aggregates
```

The rollup sits in the middle deliberately: it is a *transcription* rather than a summary, so any row can be checked against its own trace, and the generator exists precisely so that no hand-edit can slip an undeclared aggregation into it. That defect is not hypothetical — `60499b2` corrected exactly one, a silent outlier exclusion in the claims file, and it is why the generator was written.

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
├─ all-runs-rollup.csv          DERIVED, not a trace. One row per trace summary
│                               across every block, 142 runs, path-sorted, with NO
│                               aggregation of any kind. Regenerate rather than
│                               hand-edit: `python3 scripts/rebuild-results-rollup.py`
│                               is idempotent and is the only sanctioned way to
│                               extend it
├─ takeover-claims.md           DERIVED, and the analysis layer. The headline
│                               arithmetic — margins, crossover points, savings per
│                               ten hours — computed from the rollup's medians by a
│                               method the file states. It is the fact sheet the
│                               write-up and the website pages quote, which is why
│                               its corrections are recorded inside it rather than
│                               only in commit bodies
└─ night-block-2026-08-25/      PHASES B-E — the class hunt: training-regime class
   │                            screens, both ops-per-kernel cap sweeps, and rounds
   │                            2 through 7b. 11 MB+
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
   ├─ r5-<cell>-<arm>-r<n>.jsonl
   │                            round 5: five more SHAPE variants — mlp@513/1537/3073
   │                            and attention@260/516. STOCK PAIRS ONLY by design;
   │                            full beat none on every one of the five by margins the
   │                            medians show directly, and a screen that one-sided
   │                            answers the class question without spending a
   │                            selection fee. None of these five has a forward-only
   │                            counterpart, so they extend the full class rather
   │                            than defecting from anything
   ├─ r6-<arch>-<arm>-r<n>.jsonl
   │                            round 6: three architectures this repository had never
   │                            trained — contrastive, gemm, moe. The moe blaze run
   │                            here is the CAPPED one, fee_is_lower_bound true, and
   │                            it is superseded by r7's clean pair
   ├─ r7-<arch>-<arm>-r<n>.jsonl
   │                            round 7: the PRODUCTION four — gpt_mini, resnet_mini,
   │                            lstm_char, autoencoder — plus the moe clean re-run at
   │                            raised caps. r7-lstm_char-blaze_adaptive-r2 is round
   │                            7b, the post-cooldown reproduction; its r1 sibling's
   │                            window is a thermal staircase and is not quotable
   ├─ orchestrator.log          phase-by-phase timing for the whole night, including
   │                            the dataset byte-count verification that runs before
   │                            any binary starts
   ├─ round2.log … round7.log   per-round progress, one timestamped line per run.
   │                            round5.log's "mean full= none=" lines are EMPTY — a
   │                            wrapper defect captured log chatter instead of the
   │                            rates, which also killed that round's automatic
   │                            planner-run trigger. It cost nothing, because full
   │                            won every round-5 screen by a margin the raw medians
   │                            carry, and round 6 parses the raw file after the
   │                            round instead. Read round 5's rates off the traces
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

## What the whole night block returned — read off the rollup, 2026-08-25

The 27-run table above is Phase A alone. Rounds 5, 6 and 7 finished the class hunt, and the headline is that **the training-regime class map is now complete at one architecture per class**, which is the contingency rule the owner set. The classification itself is owned by `crates/blaze-bench/CLAUDE.md`; what belongs here is the evidence each verdict rests on and the traces that carry it.

```
class            member          the evidence in this folder                verdict quality
──────────────────────────────────────────────────────────────────────────────────────────
intermediate     moe             r7-moe-blaze_adaptive-r1/r2: SAME plan     STRONGEST result
  (strongest)                    [0][1][rest], settled step 7957 TWICE,     in the folder
                                 windows 122.63 / 123.19 ms at 2.24% /
                                 2.08% bands, both VERIFIED bit-identical
                                 with the plans observed to differ
no fusion        lstm_char       screens r7-lstm_char-stock_none 274.75 /   the class's only
  (the witness)                  273.34 against stock_full 352.86 / 351.83  witness under a
                                 — 22% apart, far outside 2.7-8.7% bands.   backward pass
                                 Planner found it live twice across 134
                                 boundaries (settle 2057 / 2047), VERIFIED
                                 within rounding (9.51e-10 / 1.16e-10)
full             contrastive     r6-contrastive: full 53.35 / 53.77 against full-class is
                 + 11 others     none 62.42 / 59.14; the planner then kept  crowded — it
                                 the framework's plan across 88 boundaries  holds most of
                                 at a 198 s fee, equivalence correctly NOT  the repertoire
                                 exercised because it settled on nothing
                                 of its own
unresolved tie   gemm            r6-gemm: full 5.92 / 5.66 against none     a genuine tie,
                                 6.51 / 5.70 — bands 4.77-13.58% swallow    kept as a result
                                 the gap whole. No planner run: there is
                                 nothing to select between
unresolved tie   resnet_mini     r7-resnet_mini: full 184.78 / 184.21       1.5% inside
                                 against none 186.67 / 187.53              1.1-2.2% bands
```

Two cells in that block are honest nulls rather than classifications, and both are recorded as such:

**`gpt_mini`'s equivalence verdict is INCONCLUSIVE, and it is the probe-scope gap arriving on schedule.** The planner chose an intermediate (`[first 21 ops][rest]`, settle 6727, fee 732 s) whose within-run advantage over the framework plan measured in the same thermal state is about 1% — 94.09 against 95.10. But **both probes dispatched identically**, so the two plans were never observed to differ and the bit-identical agreement says nothing. The mechanism is train-only structure: `gpt_mini` carries dropout, so stream positions chosen on the *training* graph need not alter the *inference* graph the probe runs. This is not a defect in the night's protocol; it is the limitation `crates/blaze-bench/src/training/CLAUDE.md` predicted in prose, now measured.

**`autoencoder` is a weak cell, not a classified one.** It leans full (2.80 / 2.89 against 3.29 / 4.03) but its bands are **32-35%** on a 2.8 ms step. At that step size the band is measurement granularity rather than workload variance, and nothing should be read off it.

---

## Traps


- **A `.jsonl` whose summary carries `fee_is_lower_bound: true` has no quotable window.** The planner was still rotating candidates when the measurement window opened, so the band describes the rotation rather than a plan's rate. mlp r3 above is the worked example, at 12.20% against a 0.7% sibling. **The direction of the bias, when such a window is read anyway, is against adaptive**: a window containing search steps includes candidates slower than the settled plan, so the mixed median reads slower than the settled rate. Measured directly on moe, 2026-08-25: the capped round-6 run's mixed window read 124.4 ms where round 7's clean settled windows read 122.6/123.2 ms with 2.1-2.2% bands — the mixed figure under-sold the settled one by ~1%.
- **A window can be a cooling curve rather than a rate, and the signature is MONOTONIC QUARTER MEDIANS.** Split any window into quarters and take each median: a rate wobbles around a level, a thermal staircase climbs. The worked example is `r7-lstm_char-blaze_adaptive-r1`, whose quarters read **308 / 325 / 370 / 428 ms** with a last-100 mean of 528 — after roughly 17 minutes of continuous ~350 ms stepping had saturated the chassis. Its 355.98 ms median at a **64.46%** band is not a rate and is not quotable against the screens' 274. The band alone is nearly enough to catch it, but the quarters are what say *why*, and they distinguish a staircase from ordinary noise. `r2`, run after a 10-minute cool-down, is the clean sibling: 283.43 ms at a 2.12% band, same binary and same configuration. **The r1/r2 pair is itself the measurement of the effect** — 356 dirty against 283 clean.
- **The thermal asymmetry between arms is systematic, and its direction is against Blaze.** Every `blaze_adaptive` measurement window arrives *pre-heated by its own multi-minute selection fee*, while a `stock_*` screen starts two minutes after a cold start. So a blaze window and a stock screen are not taken in the same thermal state, and where the protocol errs it understates Blaze. Two consequences worth carrying: a cross-run blaze-versus-screen rate comparison is apples-to-oranges (gpt_mini's 94 ms against its screens' 82 is a level shift, not a plan effect — that run's own pre-selection framework-plan rate read 95.1); and the effect only becomes visible on workloads heavy enough to saturate the chassis, which is why lstm at ~350 ms/step showed it and attention at 33 ms never did. What survives a contaminated window is the **choice**, because selection compares candidates interleaved minutes apart so shared drift cancels inside the comparison — the reasoning the whole protocol rests on.
- **`drift_slices_overlap: true` makes the drift check meaningless**, not merely weak. Below 200 window steps the first-100 and last-100 slices share samples and can come out byte-identical, which reads as perfect stability and is arithmetic.
- **`cap4c-*` is thermally contaminated and `cap4r-*` is not.** They differ by one character in the prefix and by their entire evidential value. Round 3's confirmation block saw rates jump ~15% for reference and cap alike mid-run; round 2's refinement produced three alternated pairs that separated without overlap.
- **`equivalence: INCONCLUSIVE` is not a pass.** It is bit-identical agreement between two probes that were never shown to have run different plans. Quoting it as verification repeats the exact defect `dff6f32` was written to close.
- **A cut position in a training trace is a STREAM position and does not map onto the forward-only ones.** The same graph discovers an order of magnitude more boundaries under a backward pass — attention goes from 5–8 to 99 — so bit *n* of a forward-only mask does not select the decision it selected there. A forced plan under autodiff is an exploration tool, never a replay of a forward-only winner.
- **These directories are append-only in spirit.** Re-running a block writes a new dated directory; it never overwrites an old one. A trace that has been cited by a commit body is part of that commit's evidence and outlives whatever superseded its conclusion.

---

## Source authority

Within this folder the `.jsonl` traces win over everything else — over `all-runs-rollup.csv` and `takeover-claims.md` by the three-tier ranking at the top of this file, and over the `-raw.txt` tables and the `.log` files, because the tables are the orchestrator's rendering of the traces and the logs record what was attempted rather than what was measured. `arguments-ledger-snapshot.md` is the weakest source here by design — it is a dated snapshot of an argument, and where it disagrees with a trace the trace is right.

Outside this folder, the analysis lives in `crates/blaze-bench/CLAUDE.md` (the classification tables), `crates/blaze-bench/src/training/CLAUDE.md` (the training regime), and the commit bodies of `12311d9` and `cc5d22f`. Those cite this folder; this folder cites nothing.

---

## Gaps and planned work

- **No `.gitignore` policy is written for this folder yet.** It holds 18 MB across two blocks and grows by roughly 7–11 MB per measurement night. Nothing has decided whether traces are kept indefinitely, pruned to summaries after a result is published, or moved out of git entirely. That decision wants making before it is forced by repository size, and it is the owner's rather than a sweep's.
- **`all-runs-rollup.csv` has a generator and `takeover-claims.md` does not.** `scripts/rebuild-results-rollup.py` scans every trace under this folder and emits one row per summary — no aggregation, path-sorted, idempotent, so re-running it after a new block is the sanctioned way to extend the file and a hand-edit is not. It was written on 2026-08-25 after the rollup was found to be the one committed artefact with no reproducible builder, which is the condition that let a silent outlier exclusion survive in the claims file (`60499b2`). Verified against the hand-built file before replacing it: 55 pure additions, zero changed rows, zero dropped. **The claims file still has no such generator**, and its arithmetic is therefore hand-computed against a stated method — which is why every correction to it lives inside it rather than only in a commit body.
- **The night block's orchestration was never committed** — `orchestrator.log` is here, the script that wrote it is not, so this block is not reproducible from the repository alone. **The gap widened rather than closed on 2026-08-25**: rounds 5, 6 and 7 ran through the same uncommitted orchestration, and the only script that landed from that whole night is `rebuild-results-rollup.py`, which post-processes results rather than producing them. Round 5 is the sharpest argument for closing it — its wrapper defect (log chatter captured instead of rates, killing the automatic planner-run trigger) is exactly the class of bug a committed, reviewable script does not keep. **`scripts/CLAUDE.md` owns that gap and carries its evidence**; it is named here only because a reader arriving at these traces will ask where they came from.

## Place in the whole

This folder is downstream of everything and upstream of the write-up. `crates/blaze-bench` produces the traces, `scripts/` drives the blocks that produce them, and the write-up — the project's actual deliverable — is what will cite them. The root `CLAUDE.md` carries the project's state; this folder carries the receipts behind it.
