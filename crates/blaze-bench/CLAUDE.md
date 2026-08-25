# blaze-bench — the measurement rig, and blaze-core's first consumer

The rig that answered the v1 gate, and then survived it. It was written as a throwaway experiment to decide whether Blaze exists; the gate passed, and the rig became the thing that drives `blaze-core` against real hardware and checks the planner still agrees with what v1 measured by hand.

**It is deliberately thin.** Everything that decides anything — enumeration, the confirm gate, the measurement protocol, the equivalence check, selection — lives in `blaze-core`. This crate owns the architectures under test, the terminal presentation, and the comparison branches, so that adding an architecture cannot get the measurement wrong. That claim was tested ten times on 2026-08-24: the classification sweep's four, batch 1's five and batch 2's `shared_trunk` each landed as a network file, an adapter arm and an enum variant, and not one of them touched measurement code. Four families would have been a weak test of that boundary; fourteen is not.

The measurement protocol is still the one thing that must not drift, because numbers taken under a different protocol cannot be compared with numbers taken under this one. **It no longer lives here.** It is `blaze-core/src/measure_candidate_plans.rs` (how a sample is taken) and `blaze-core/src/summarise_timing_samples.rs` (what a set of samples means).

**Since 2026-08-24 the crate carries a second, differently-shaped thing: `src/training/`, the project's first backward pass.** Everything under `networks/` is a fusion *topology* — a forward graph on random weights, chosen for the fusion problem it poses, with no loss, no gradients and no optimiser. The training tree is ten models that actually train, on real datasets, with real gradients and a real optimiser step. Three founding workloads, one per forward-only fusion class; three added on 2026-08-25 for the no-fusion hunt (`contrastive`, `gemm`, `moe`), each transcribing a graph this crate already measured forward-only at the shape it was measured at; and four added the same day for the **production round** (`gpt_mini`, `resnet_mini`, `lstm_char`, `autoencoder`) — real architectures with real trainer features, because the first six are fusion topologies wearing a loss rather than how networks are actually trained. `src/training/CLAUDE.md` owns their shapes, hypotheses and the framework traps they walked into. It is shared **by source** with `blaze-baseline` exactly as `networks/` is, and its loop is deliberately ordinary: nothing in it applies a candidate, times a plan or interleaves anything. That ordinariness *is* the product claim — the planner has to work inside a loop it does not control, and a loop written to help it would prove nothing about the case this project argues for.

**All the forward-only numbers in this file are forward-only, and that qualifier now has teeth.** It used to read as a caveat about coverage — roughly a third of a training step. The training tree turned it into a statement about the *instrument*: adding a backward pass changes the merge decision set itself, on every architecture measured (see *What autodiff changes* below). Read every cell in the classification table as a property of the forward graph, never of the architecture.

## The map

```
blaze-bench/
├─ CLAUDE.md                        this file
├─ Cargo.toml                       path deps on vendor/burn-blaze — the PATCHED checkout,
│                                   not burn-stock. `test-util` on burn-fusion exposes
│                                   FusionInspector. burn's `dataset` + `vision` are on
│                                   UNCONDITIONALLY (MNIST, for the training tree), and the
│                                   feature list must stay IDENTICAL to blaze-baseline's —
│                                   see the traps. The old opt-in `mnist` feature is GONE
└─ src/
   ├─ main.rs                       the branches and the whole env-var surface. Reads
   │                                config and budget from the environment, builds one
   │                                workload, hands it to blaze-core. Also owns `forced`
   │                                mode, the single fixed-plan arm branch 1 drives, and
   │                                the `--train` dispatch, which is tried BEFORE
   │                                BLAZE_BRANCH is read at all
   ├─ construct_bench_workloads.rs  turning an architecture choice into something
   │                                blaze-core can drive: one adapter per architecture,
   │                                `WorkloadConfig`, and the fixed WEIGHT_SEED
   ├─ run_workload_through_burn.rs  the ONLY place in this crate that touches Burn's
   │                                `blaze_plan_control`. Applies a candidate, bumps the
   │                                plan generation, runs, syncs, reports what fused
   ├─ render_terminal_output.rs     terminal presentation, treated as a deliverable
   ├─ comparisons/                  the FOUR benchmark branches — see its own CLAUDE.md
   │  ├─ CLAUDE.md
   │  ├─ mod.rs
   │  ├─ explore_adaptive_selection.rs
   │  ├─ observe_adaptive_runtime.rs
   │  └─ train_real_workload.rs     branch 4's Blaze half: the observer that engages the
   │                                planner, watches it decide and drives the equivalence
   │                                gate. It lives HERE rather than under training/ because
   │                                it is the one piece the stock arm cannot compile
   ├─ training/                     the REAL TRAINING WORKLOADS — the project's first
   │                                backward pass. Shared by source with blaze-baseline,
   │                                so nothing here may name blaze-core, blaze-burn,
   │                                burn_fusion or the patch — see its own CLAUDE.md
   │  ├─ CLAUDE.md                  the folder's memory: the constraint, the three
   │  │                             workloads, the two-phase run shape, its measurements
   │  ├─ mod.rs                     the module contract, and run_training_job(), which both
   │  │                             binaries call with different observers
   │  ├─ parse_training_arguments.rs the shared flag CLI and the two run shapes
   │  ├─ load_real_datasets.rs      MNIST via burn's MnistDataset, tiny-Shakespeare from
   │  │                             data/, and DeterministicSampler — the seeded index
   │  │                             stream that makes both arms train on the same examples
   │  ├─ define_real_training_models.rs the three #[derive(Module)] models
   │  ├─ build_trainable_workloads.rs one training step per architecture, the probe, and
   │  │                             the two devices — the only file here that touches Burn
   │  ├─ run_hand_rolled_training_loop.rs the ordinary loop, the two phases, and the
   │  │                             TrainingObserver seam that keeps the planner out of it
   │  └─ write_training_trace.rs    JSON Lines, hand-rolled rather than serde, because
   │                                every dependency added here has to be added to the
   │                                baseline's separate lockfile identically
   └─ networks/                     the FOURTEEN architectures under test, one subfolder
      │                             each — see its own CLAUDE.md for what each poses,
      │                             which mechanism it targets, and why they share one
      │                             memory file rather than carrying one apiece
      ├─ CLAUDE.md
      ├─ mod.rs                     the `Architecture` enum and `parse`/`all`; the
      │                             authority on the alias list
      ├─ attention/           INTERMEDIATE   the founding four
      ├─ convolutional/       FULL
      ├─ elementwise/         FULL
      ├─ mlp/                 FULL @1024, NONE @1025 — the alignment flipper
      ├─ squeeze_excitation/  FULL           the classification sweep, 2026-08-24
      ├─ group_norm/          FULL
      ├─ gemm_epilogue/       UNCLASSIFIABLE — envelope inside its own band
      ├─ depthwise_separable/ FULL
      ├─ layernorm_seam/      FULL           batch 1, 2026-08-24
      ├─ qk_rmsnorm/          INTERMEDIATE
      ├─ contrastive_head/    NONE
      ├─ moe_gate/            INTERMEDIATE — the largest interior margin held
      ├─ aligned_norm_gelu/   FULL
      └─ shared_trunk/        NOT CLASSIFIED — batch 2's control, never timed
```

## Five branches, selected by `BLAZE_BRANCH`

```
selection   default. The planner across the architectures in `known_conclusions()`
            — SEVEN as of 2026-08-24, four of them v1's hand measurements and
            three measured through this branch. Not every classified
            architecture: batch 1's five carry settled categories and have not
            been added, so the branch under-covers the repertoire by design
            rather than by drift
single      the planner on one architecture (BLAZE_NETWORK)
forced      one fixed plan, timed, planner switched off. The arm branch 1 drives
adaptive    the live-loop observer: planner on, ordinary loop, watch what it decides
            — and, since 2026-08-24, supply the probe that makes the planner PROVE
            its choice numerically equivalent before keeping it. The verdict prints
            as the branch's honesty line, including when nothing was verified
smoke       does this architecture run, and are its outputs numbers? No planner,
            no timing — added 2026-08-24 as the gate a new network passes before
            it is allowed near a measurement
```

**Branch 4 is not a sixth value here, and saying otherwise would be a lie of a subtler shape.** The real training mode is reached by the `--train` flag, parsed in `main.rs` *before* `BLAZE_BRANCH` is read at all; with no `--train`, the parser returns `Ok(None)` and every branch above runs exactly as it did. The reason it is a flag rather than an environment variable is that the same invocation has to drive **two binaries** — this crate and `blaze-baseline`, which shares the parser by source rather than by dependency — and a flag list is the surface a person drives by hand while reading a trace. See *Real training workloads* below.

**`smoke` exists because timing does not check correctness.** A forward pass returning nothing but NaN produces a respectable median and a tight band, and every other branch here would report it as healthy. The smoke branch reads the output back to the host, inspects every value, and exits non-zero naming the first offender — which is the only cheap way to tell a new network apart from a broken one. Its wall-clock numbers are not measurements and must never be quoted as such.

`selection` covered four architectures for as long as only four had been measured — an unclassified architecture appearing there would assert a result nobody had taken. The 2026-08-24 classification sweep measured four more and `known_conclusions()` grew to seven: `se`, `gn` and `dws` joined as full-fusion members, each with the shape it was measured at. `gemm` did **not** join, because it has no settled category and the branch's whole contract is that every entry carries a verdict someone can be held to. **Batch 1's five then settled without joining**, so seven is no longer the classified set — it is a subset of it, and closing that gap is in the planned work below.

**The enlarged `selection` branch was run end to end on 2026-08-24 and all seven conclusions reproduced.** It had been carried as an explicit unverified since `487fa0f`: each of `se`, `gn` and `dws` was measured through `run_one`, the same function the branch calls, so what was untested was never the measurements behind the entries — only the branch's own expectation-matching across the enlarged set. That is now tested, `BLAZE_BRANCH=selection ./target/release/blaze-bench`, exit 0:

```
attention   intermediate   speedup  4.28%   band 1.83%   SNR  2.3×   ✓
mlp @1025   no fusion      speedup 18.57%   band 1.70%   SNR 10.9×   ✓
chain       full fusion    framework's plan held                     ✓
cnn         full fusion    framework's plan held                     ✓
se          full fusion    framework's plan held                     ✓
gn          full fusion    framework's plan held                     ✓
dws         full fusion    framework's plan held, unfused +11.88%    ✓
```

**Read the two margins against their hand-measured originals rather than in isolation**, because one of them looks weaker than the result it confirms. Attention returns 4.28% where the gate measured 4.22%, which is the same effect to within a twentieth of a percentage point — but at 2.3× signal-to-noise against the gate's 7–17×. Nothing regressed: a classification pass runs a far shorter budget than the gate run did, so it resolves the same effect less sharply. The margin is the number to compare; the SNR is a property of how long the pass was given. MLP's 18.57% against its hand-measured 19% behaves the same way and happens to keep its resolution.

A mismatch on `se`, `gn` or `dws` would still be a bug in the expectation plumbing before it was a wrong hand measurement, since those three were measured *through this branch*. A mismatch on the founding four — attention, mlp, chain, cnn — is the serious case, because it would implicate either the planner or a v1 hand run.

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
| `BLAZE_NETWORK` | `attention` | architecture for `single` / `forced` / `adaptive` / `smoke` — fourteen as of 2026-08-24: `mlp`, `chain`, `attention`, `cnn`, `se`, `gn`, `gemm`, `dws`, `lnseam`, `qk`, `contrastive`, `moe`, `lngelu`, `trunk` (aliases in `networks/mod.rs:143`). The rejection message derives its list from `Architecture::all()` rather than restating it, so **that** message is the authority and this row is a convenience that can go stale — it already had, by six families, before batch 2 |
| `BLAZE_PLAN` | `full` | `forced` only: `full` or `none`/`unfused` |
| `BLAZE_STEPS` | 400 | steps in the observed loop (`adaptive`); forward passes before readback (`smoke`, default 20) |
| `BLAZE_QUIET` | unset | suppress the pretty output |
| `BLAZE_BATCH` | 256 | batch size |
| `BLAZE_WIDTH` | 1024 | model width |
| `BLAZE_DEPTH` | 8 | depth (residual blocks / chain length / conv layers) |
| `BLAZE_EXPANSION` | 4 | feed-forward expansion ratio |
| `BLAZE_SEQ` | 256 | sequence length (attention) |
| `BLAZE_EMBED` | 768 | contrastive only: embedding dimension. Held separate from `BLAZE_WIDTH` on purpose — reusing width would make `describe()` and every recorded shape ambiguous about which dimension moved |
| `BLAZE_EXPERTS` | 4 | MoE only: expert branches — the **fan-out width** knob, held separate from `BLAZE_EXPANSION` on purpose. Cost scales directly with it because the mixture is dense, so every expert sees every token |
| `BLAZE_HEADS` | 2 | shared-trunk only: consumer chains hanging off the one reduction trunk. The same fan-out knob as `BLAZE_EXPERTS` with the gate removed, which is the whole reason that family exists. Zero is rejected by name |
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

Everything unset must be bit-identical to stock Burn. That invariant is priced, not assumed, and it is **re-priced whenever the patch changes** — the figure is a property of the patch in the tree, not a fact established once. Re-measured 2026-08-24 against the current patch, superseding the `9ab838d` figure that predated `a524711` and `5f62693`:

```
plan     stock        blaze        overhead   band     rounds
full     43.244 ms    43.188 ms      −0.13%   0.31%    10
none     44.720 ms    44.715 ms      −0.01%   0.46%    10
full     43.138 ms    43.077 ms      −0.14%   0.32%    22
none     44.912 ms    44.917 ms      +0.01%   0.52%    22
```

Two independent runs at 10 and 22 rounds agree to within 0.02 percentage points on both arms, which is a far tighter statement than either run's own band: the per-round band measures within-run dispersion, while the reproducibility of the *difference* across independent runs is the uncertainty that actually applies to the overhead figure. **The patch is free at |overhead| ≤ 0.14%**, an order of magnitude under the smallest effect the project claims (~1.5%).

The band did **not** tighten when the rounds were more than doubled — 0.31% → 0.32% and 0.46% → 0.52%. That makes ~0.3% a resolution *floor* for this shape on this machine rather than a sampling artefact, so adding rounds is not the lever that would sharpen it; quieting the machine is.

**The run carries its own validity check, and it is worth restating because the script does not perform it.** Within *each* binary separately, the forced `none` plan sat 3.4% above the forced `full` plan, matching attention's independently known +3.53% fused-versus-unfused gap. Had the two forced plans been indistinguishable inside one binary, the configuration would not have bound and the whole comparison would have been void while still printing a respectable overhead number. Check that column before reading the overhead column.

## Real training workloads — branch 4, and what a backward pass changed

Three models that actually train, added 2026-08-24. Each is the trainable counterpart of a cell this project already classified forward-only, so the categories stay comparable rather than starting from nothing:

```
arch       dataset             shape                              mirrors the cell
─────────────────────────────────────────────────────────────────────────────────
cnn        MNIST 28×28         batch 64 · 32 channels · depth 2   FULL fusion
mlp        MNIST flattened     batch 256 · width 1025 · depth 8   NO fusion
                                 · expansion 4                     (ALIGNMENT, not
                                                                    oddness)
attention  tiny-Shakespeare    batch 8 · seq 256 · dim 256        INTERMEDIATE — the
             65-char vocab       · 4 blocks · CAUSAL mask          only interior optimum
```

Two honest divergences from the forward-only cells, both deliberate and both recorded in `define_real_training_models.rs`:

- **The CNN's depth is 2, not the bench cell's 3.** Pooling halves each spatial dimension and MNIST is 28×28 against the cell's 64×64, so a third block would pool a 7×7 feature map.
- **The language model's attention is causal and the bench's is not.** A next-character objective over bidirectional attention lets position *i* read its own target, so the loss would collapse toward zero and "a real gradient step is happening" would become trivially, falsely passable. The mask is an additive `[batch, seq, seq]` tensor, which makes this graph a **slight superset** of `networks/attention/` — one extra elementwise add per block. Any comparison between the two carries that caveat; they are not the same graph.

**Width 1025 is not a typo and must not be rounded.** The residual MLP refuses fusion at 1025 and wants it at 1024, on alignment rather than oddness. A rounder width silently moves the model into the full-fusion category and nothing would report that it had happened.

### What autodiff changes — the finding that reframes everything forward-only

Merge boundaries discovered on the same architectures, forward-only against a real training step:

```
                forward-only    under autodiff
cnn                        0              16     the merge axis was EMPTY and is not
mlp                        5              51
attention                5–8              99
```

The CNN row is the sharp one. Every claim in this file that Burn "accepts zero block merges on a convolutional graph" was a property of the *forward instrument*, not of the architecture: the backward pass alone puts sixteen decisions on an axis previously described as structurally empty. Nothing in the classification table is wrong — it was measured honestly under the protocol it names — but every one of its cells is now explicitly forward-only, and none of them can be quoted as a statement about training.

### The headline reversed across seven rounds, and the no-fusion class MOVED rather than emptied

**This section originally read "the planner keeps Burn's own plan on all three architectures" and that is no longer the state of the evidence.** It was true of the first round measured (`579648b`/`6b31823`): on cnn, mlp@1025 and attention@256, neither of the project's two forward-only wins reproduced — attention's −4.22% intermediate did not, mlp@1025's −19% no-fusion did not, and the planner kept the reference plan on all three. Rounds 3 and 4 (`cc5d22f`) then measured the remaining forward-only *no-fusion* members and found the opposite result on both:

- **Round 3 — attention@257**, with the fee-wait caps raised past the ceiling that had capped round 2 mid-search (`45c2cdd`): settles on the same intermediate partition (`[0 1][2 3][rest]`) in all three repeats, verified bit-identical with the plans proven distinct, at 33.35 ms/step against stock-none 35.07 ms and stock-full 36.32 ms.
- **Round 4 — attention@258**: full BEATS none under training (26.57 vs 27.31 ms/step) — itself a reversal of the forward-only verdict on that shape, which was NO-FUSION at −16.51% — and the planner then finds an intermediate beating both, 26.04 ms/step, settling at step 7077, verified equivalent. `mlp@1026` defects to full fusion like its width siblings and the planner correctly keeps the framework's plan there.

**Every forward-only NO-FUSION winner defects under training.** Six of six forward-only no-fusion candidates measured under a real training step — mlp@1025, mlp@1026, mlp@2049, attn@257, attn@258, attn@384 — have each landed full-class or intermediate-class rather than reproducing their forward-only no-fusion verdict.

**This section previously concluded "so the no-fusion class is now empty under training", and round 7 falsified that on 2026-08-25.** The defection result above is unchanged and still holds; what does not hold is the inference drawn from it. `lstm_char` — Burn's own two-layer `Lstm` with dropout and AdamW — measures no fusion **22% faster** than full fusion on the stock screens (274.7/273.3 against 352.9/351.8 ms/step, far outside 2.7-8.7% bands), and the planner independently settled on no fusion across 134 boundaries in both repeats, verified within rounding. So the class **moved rather than emptied**: a backward pass relocates no-fusion from wide feed-forward graphs at unaligned widths to a recurrent one, and no forward-only screen would have found it, because nothing in the forward repertoire resembles a timestep loop. The two halves must travel together — "the forward winners all defect" and "training has its own winner" are different claims, and stating only the first is what produced the emptiness error. **The FULL-FUSION class does not survive intact either**: cnn stays full-class, but attention@256 (forward-only intermediate) also settled full-class in round 1, and rounds 3–4 add two more shapes where the training-regime verdict differs from the forward-only one. Read this as a property of the *regime change*, not as "training washes out the forward-only findings" — see the training-regime class map immediately below the forward-only matrix, which is kept as a separate table for exactly this reason: blending the two regimes into one table is the mistake this section existed to correct in the first place.

**The task-27 equivalence gate has now fired, on both remaining forward-only no-fusion shapes, and the earlier blanket claim that it "has never fired under autodiff" is corrected.** It is built, wired and driven by `comparisons/train_real_workload.rs`, and it verified round 3's and round 4's winning intermediates as bit-identical to the reference plan before either was accepted. **The "attention shapes only" scope this paragraph used to state was superseded on 2026-08-25 by rounds 6 and 7.** The gate has now fired VERIFIED on two further architectures: `moe` (bit-identical, plans observed to differ, both repeats) and `lstm_char` (within rounding at 9.51e-10 / 1.16e-10 relative — the accumulation-order signature of running unfused — plans observed to differ, both repeats). It also fired INCONCLUSIVE on `gpt_mini`, which is its own outcome rather than a pass: both probes dispatched identically, so the plans were never observed to differ, and that is the inference-stream scope gap `src/training/CLAUDE.md` predicted from dropout's device gating. What is still true, and is the honest scope of what has been checked: the gate has fired on **the winning plan in every case, never on a rejection**. It has never fired on `cnn` or `mlp`, because the planner has kept the reference plan on both in every training round measured so far, and a planner that keeps the reference plan has nothing to verify (the observer reports this as *"not exercised — the planner never settled on a plan of its own"*, phrased so "not checked" and "checked and fine" cannot be read as the same thing). And the rejection branch — a candidate that differs numerically and gets correctly refused — has still never fired on hardware anywhere in this project; selection still times candidates without an independent confirmation that they differ before timing them (open by design, `blaze-burn`'s planned item 5). The gate is proven to work on the winner it is asked to verify; it has not yet been proven to catch a wrong one.

### The crate's own numbers, with their provenance

Apple M5, macOS 26.5.2, Burn `0.22.0-pre.2` @ `2c06be35` + `patches/burn.patch`, 2026-08-24. Blaze arm, 10-second measurement window:

```
arch       settles at   fee       settled rate    accuracy
cnn         step 190    3.94 s    12.58 ms/step   93.8% at 978 steps
mlp         step 547   76.6 s    108.1  ms/step   99.6% at 627 steps
attention   step 997   67.1 s     32.50 ms/step   —  (bits per character)
```

The smoke, 9/9 configurations, 30 steps each, ~51 s total. Loss falls on all three and is **identical across all three arms** — cnn 2.3197 → 2.2182, mlp 2.3512 → 0.3230, attention 4.1693 → 3.7835 over 20 steps. That identity is not a nice property, it is the *evidence the shared-by-source arrangement runs one program twice*: two binaries compiled against two different Burns, drawing the same batches from the same seeded sampler, producing the same trajectory. On the MLP and the language model it is identical to all six decimal places the trace records; on the CNN the two arms sharing a fusion plan agree exactly while `stock_none` differs in the seventh significant figure (`2.319740` against `2.319741`), which is the f32 accumulation-order signature of running unfused and the same ~1e-7 relative difference already recorded for the unfused endpoint. Identical where the plan is identical, machine epsilon apart where it is not. A divergence larger than that would mean the arms had stopped being comparable, and it would not otherwise announce itself.

**Every per-step figure a smoke run prints is indicative only.** The first several steps of any run pay kernel compilation and autotune, no arm is warmed, and no arm has settled. They exist to size the real runs. The trace records `smoke`, and the driver prints the caveat, precisely because a number in a file gets quoted by the first reader who finds it.

Anything that compares arms or makes a product claim belongs to the root `CLAUDE.md`, which owns it. **`src/training/CLAUDE.md` is the folder's own memory and owns the fuller set** — the fee ranges across repeats, the per-architecture run shapes, the trace's line kinds, and the hypotheses for why the forward-only wins do not reproduce. What is here is the crate-level summary; open that file before changing anything inside the tree.

### Driving it

The flag CLI is shared by source with `blaze-baseline`, so both binaries parse all of these. The forced-plan pair is the exception and is refused by the stock binary, which has no plan control to honour it with:

| Flag | Default | What it does |
|---|---|---|
| `--train <arch>` | — | `cnn`\|`conv`\|`convolutional`, `mlp`\|`mlp1025`\|`residual`, `attention`\|`attn`\|`lm`, and since 2026-08-25 `contrastive`\|`contr`, `gemm`\|`tower`, `moe`\|`mixture`. **Its absence is what keeps every other branch untouched** — no `--train`, no training mode |
| `--steps N` | — | run exactly N steps, no phases. Ad-hoc, and what `--smoke` uses |
| `--window-seconds S` | 60 | the protocol shape: phase A until the arm's own condition, then S seconds of settled training. Mutually exclusive with `--steps`, and the parser rejects both together rather than honouring one silently |
| `--smoke` | off | 30 steps, and marks the run as a smoke in the trace. Thirty rather than five, because a five-step mean is a measurement of the compiler |
| `--trace <path>` | none | JSON Lines, written as the run happens: header, events, per-step lines, summary |
| `--arm <label>` | `unlabelled` | recorded verbatim. The binary knows whether it is patched or stock; it cannot know which fusion setting `burn.toml` put stock Burn on, so the driver states it |
| `--repeat N` | 1 | a label for the trace, not a loop |
| `--lr` / `--seed` / `--data-dir` | 1e-4 / `0xB1A2E_5EED` / `data` | learning rate, sampler seed, tiny-Shakespeare's directory |
| `--width N` | 1025 | the residual MLP's hidden width. The class-screen axis; the default is the measured cell and a test asserts it |
| `--dim N` | 256 | the attention model's dimension. Same, and `attn@384` is divisible by 128 and still refused fusion forward-only, which is why this is a separate axis from the MLP's alignment one |
| `--experts N` | 4 | the mixture-of-experts' branch count, and the only axis swept on the three no-fusion-hunt workloads. The bench measured E=2/4/8 at −6.87%, −9.69% and −11.43%, all intermediate, with the winning cut set invariant across them |
| `--veto-boundaries L` | none | forced plan by explicit stream position, comma-separated. **No position ceiling — the forced control to prefer** |
| `--veto-mask N` | none | forced plan as a `u64` bitmask, decimal or `0x`. **Reaches positions 0–63 only** (see below). Patched binary only |
| `--help` / `-h` | — | prints the flag surface and exits without running |

Passing `--width` to an architecture without a hidden width, `--dim` to one without a model dimension, or `--experts` to one without experts, is **refused** rather than ignored: honouring it silently would produce a trace saying `mlp@1025` while the command line said 2049, and the only reader who notices is one explaining a result that was never measured. `--veto-mask` and `--veto-boundaries` together are refused too — the patch OR-s them, so the resulting partition could not be attributed to either.

Every other unknown argument is **ignored rather than rejected**, because both binaries are also environment-driven and are launched by scripts that pass their own things. `--help` is carved out of that because, combined with `--train`, being ignored meant silently starting a sixty-second measurement.

**A veto MASK cannot address a training graph.** `should_veto_merge` tests `boundary < 64` before consulting the bitmask at all, and a training graph's boundaries run far past that — measured on attention under a backward pass, **42 of 99 discovered boundaries are below the ceiling and 57 are not**. So a mask sweep that finds nothing is indistinguishable from a winning cut sitting out of range, which is precisely the question a headroom separator exists to answer. The patch's own boundary-list control has no ceiling and is what `--veto-boundaries` reaches; the trace carries `merge_boundaries_maskable` on every structural run so the ceiling is visible rather than remembered.

`../../scripts/run-real-workloads.sh` is the outer loop and owns everything the binaries cannot: `--fetch-only` verifies the datasets and stops, `--smoke` builds both arms and runs all nine configurations briefly, `--full` runs the 27-run protocol — 3 architectures × 3 arms × 3 repeats, with **arm order rotated between repeats** so no arm systematically occupies the coolest slot. It snapshots and restores `burn.toml` byte-for-byte, and unlike the three older drivers it **does** build both arms rather than assuming a build.

### The two phases, and why the fee is timed rather than discarded

```
total(N) = fee  +  settled_rate × N
           ^^^     ^^^^^^^^^^^^
           once    every step, forever
```

**Phase A is the fee and is timed in full.** On the Blaze arm it runs until the planner reaches `Settled` with its verdict in; discovery, sampling under suboptimal candidates and the switches themselves are all selection's real cost, and a measurement that discarded any of it would report the flattering number. On a stock arm there is nothing to settle, so phase A is an *untimed* warm-up ending when step time stabilises. It gives up at 4,000 steps or 240 seconds, whichever comes first, and says so — a capped fee is reported as a lower bound rather than as a fee.

The stock arm's stability rule is **borrowed rather than invented**: the mean of the last eight step intervals against the eight before them, within 10%, which is the same rule `blaze-burn`'s planner uses to leave its own warming state. Two arms deciding "warm" by different rules would not be comparing the same kind of span.

**Phase B is the measurement window**, with every step's duration recorded at full resolution rather than summarised, because a mean cannot be un-averaged and the forecast's uncertainty envelope is the measured wobble. Readback is every 200 steps inside the window against every 10 outside it — a readback is a device round trip inside the timed region — and every step line carries `readback`, so the paying steps are excludable rather than invisible.

## Traps, every one of which actually bit

- **Timing a dispatch measures the enqueue, not the work.** This one has now bitten twice, one layer apart. First as the original rule: closing a timer without a device sync times how fast Rust enqueues. Then again in the runtime planner, which timed intervals between *dispatched strategies* — also asynchronous, so the quantity simply was not in the data and no sample count could recover it. The hook moved to `FusionBackend::sync`, which blocks until the device is finished and is the closest thing Burn has to a step boundary (`a524711`).
- **`flush` and `sync` are both required, and neither is sufficient.** Burn's fusion backend *buffers* operations to build optimisations, so without `flush` the work may not be dispatched; GPU execution is async, so without `sync` it may be in flight.
- **Two binaries with no shared constant do not fail, they flatter.** The adaptive loop ran one forward pass per step against the stock arm's five, and branch 2 reported Blaze winning by 77.8% — which is roughly 1 − 1/5. It does not present as an error, it presents as a spectacular success. `PASSES_PER_STEP` and `PASSES_PER_ITERATION` must agree with `blaze-baseline`'s copy, and the comparison script now flags any gap beyond 2.5×.
- **A "different plan" is often the same plan.** On the original five-operation MLP, `max_blocks = 1` produced a byte-identical partition to the default — same `score=410, 3 ops`. Timing them would have produced a confident number about nothing. This is now mechanically enforced: `blaze-core/src/confirm_plan_changed.rs` refuses to time two plans until it has proved they differ.
- **Logging inside the timed region destroys the measurement.** Turning Burn's fusion logger on to stdout moved the median from 0.4886 ms to 0.6828 ms and took the band from 8.5% to 22.5%. Plan readback and timing stay separate operations, which is why `observe_plan` runs its own recorded pass rather than being folded into the timed loop.
- **Min/max is not a usable noise band.** With a few dozen samples the extremes are unstable: one run reported ±8.5% peak-to-peak against an interquartile spread of 1.5%. `robust_band_pct` uses p5–p95 for exactly this reason. Note the division of labour since `5f62693`: the robust band is what gets *reported*, but what *decides* is the standard error of the mean difference — the decision compares means of ~30 intervals, whose uncertainty is about √n tighter than the raw spread.
- **A workload too small to have a plan space cannot answer the question**, and looks fine while failing. See `networks/CLAUDE.md`.
- **The shell redirect opens before the script's `mkdir` runs.** A driver script that creates its own output directory still fails if you redirect into that directory on the same command line.
- **A boundary id is a stream position, not a place in the model — and the counter restarts every segment.** "b2" in one architecture and "b2" in another are the same integer and usually the same *kind* of decision (the Linear bias-add epilogue), but they are not the same graph location, and within a single graph one id can name different operations in different segments. Never attribute a mechanism from a cut id alone; dump the op stream and look. The section above shows the one-command way to do it, untimed.
- **An arm-asymmetric noise band is contention, not a workload property.** One arm at a double-digit band while its siblings in the *same run* sit under 1% means something else was on the machine, and it is worth re-running before it is worth re-designing. `qk`'s baseline arm went from a 29.68% band to 0.27% on a quiet machine with no protocol change; a full session was nearly spent on autotune and warm-up hypotheses that the re-run excluded for free.
- **A burn feature present on one arm only does not present as a compile error — it presents as patch overhead.** Both manifests now carry `dataset` and `vision`, and the lists must stay identical. Same failure family as the `PASSES_PER_ITERATION` mismatch: the two binaries still build, still run, still print plausible numbers, and are no longer the same program. The old opt-in `mnist` feature was deleted in the same change rather than kept as a switch, because nothing ever read `cfg(feature = "mnist")` and a capability behind a flag nobody remembers to pass is off in every run that matters.
- **Nothing under `training/` may name `blaze-core`, `blaze-burn`, `burn_fusion` or the patch.** The whole tree is compiled into `blaze-baseline` against *pristine* Burn, which has none of them, so a single such reference breaks a build in a crate outside the workspace that `cargo build` at the root does not touch. The planner reaches the loop only through `TrainingObserver`; the Blaze half lives in `comparisons/train_real_workload.rs`, which the stock arm never compiles.
- **`device.autodiff()` panics if called twice.** Autodiff in this Burn revision is a property of the device rather than a type parameter, so `build_trainable_workloads::build` derives the training device exactly once and hands it out — no caller is in a position to double-call it. The verification probe deliberately runs `model.valid()` on the *inner* device against inputs built on the plain one: a gradient graph for a frozen forward pass would be waste, and extra dispatches next to the tally that decides whether two plans were observed to execute differently.
- **The probe's determinism is what stops the equivalence gate accusing the planner of something it never did.** `verify_settled_choice` runs the probe twice and attributes any difference to the fusion plan, so the probe holds a fixed batch uploaded once and runs models with no dropout and no stochastic layer. Its indices also come from a **separate sampler stream**, salted off the run's seed, so whether verification ever fires cannot change which examples training sees — sharing one stream would make the two arms diverge at exactly the moment the comparison is about.
- **MNIST's loader panics rather than erroring, and its cache has no checksum.** `MnistDataset::train()` returns `Self` with no error channel, so a cold cache with no network is a panic; and the cache gate is existence-only, so an interrupted first download leaves a truncated file that passes forever and panics inside the header read on every later run — permanently poisoning `~/Library/Caches/burn-dataset/mnist`. **The crate does not check this; `scripts/run-real-workloads.sh` does**, by verifying the four files' exact byte counts before any binary starts, and removing and refetching anything that fails. Fetching inside the binary would also have put network I/O and a progress bar inside a timed region, which this project has already been bitten by once.
- **Sizing a workload down to afford a sweep can push it under the resolution floor.** The lnseam occupancy sweep shrank its cells 16× to make five widths affordable and landed them at 70–160 ms, which is above the ~50 ms floor and still resolved only one cell of five once the machine got busy. Cost and resolution trade against each other directly, and the trade has to be made against the *effect size being hunted*, not against the floor.

## Current state — 2026-08-25

Version **1.0.0**, set by `6f1cffa` on 2026-08-25 when every crate in the workspace crossed the 1.0 line together (this file previously read 0.2.2, which was true until that commit). Builds and runs on Apple M5 / Metal against `vendor/burn-blaze` (Burn `0.22.0-pre.2` @ `2c06be35` + the Blaze patch). **Fourteen architectures, twelve classified (forward-only)** — `gemm_epilogue` is unclassifiable at both shapes tried and `shared_trunk` has never been timed; every other cell is in the forward-only table below.

**The crate gained a backward pass on 2026-08-24, and its verdict moved twice more overnight.** `src/training/` and `comparisons/train_real_workload.rs` landed committed (`579648b`, `6b31823`, `12311d9`, `cc5d22f`); branch 4 runs, its smoke passes 9/9. The verdict is no longer uniformly negative, and as of 2026-08-25 the training-regime class map is **complete at one architecture per class** across seven rounds and ten-plus architectures. Round 1 found the planner keeping Burn's own plan on all three founding workloads (cnn, mlp@1025, attention@256); rounds 3 and 4 found it winning on attention@257 and attention@258; round 5 screened five more shape variants full-class; round 6 added contrastive (full), gemm (tie) and **moe — the strongest intermediate the project holds, 13.2% past the best setting a stock user can choose**; and round 7's production four delivered **lstm_char, the no-fusion class's only witness under a backward pass**. The training-regime class map above the forward-only matrix, and *The headline reversed across seven rounds* section, own the current state; do not read the forward-only matrix as a statement about training.

All five branches run. Branch 3 is the rig-local validation that matters: driving `blaze-core` across the four architectures, **all four of v1's hand-measured conclusions reproduce through the planner** (`979e021`) — which is simultaneously evidence the planner works and evidence the hand runs were right, since a disagreement would have implicated one of them.

**The headline result numbers live in the root `CLAUDE.md`'s decision record, which owns them.** They are not restated here: a second copy is a liability, because the next correction lands in one and silently falsifies the other. What is local to this rig is the above — how it runs, what it measures, and what it enforces.

**The one exception is the per-architecture classification table below**, which this file owns because it is a property of the rig's workload set rather than a project result: it says what each architecture *is* once measured, and it is what tells the next person which shape to run and which not to bother with. The root file's result matrix owns the founding four-architecture argument and points here for the extension.

## The classification table — every architecture, every measured shape

> **⛔ CLOSED by owner decision, 2026-08-24, at 9 full / 6 none / 3 intermediate.** The evidence-matrix campaign is finished: three-plus members per category is declared sufficient, and no further hunting, building or batch design is wanted. The tally counts measured *(architecture, shape)* cells; counted as families the same evidence reads 8 / 3 / 3 — the none families are `mlp`, `contrastive` and `attention` (the last through its off-256 width screens, the same cells the 6-cell tally already counts). An earlier version of this sentence said 2, which was internally inconsistent: its cell count included the screens while its family count forgot them.
>
> **This table is now a record, not a work queue.** Rows marked `UNMEASURED`, `PROVISIONAL` or `MARGINAL` are closed in that state deliberately and are **not** outstanding tasks. `networks/CLAUDE.md`'s planned-work section lists the three half-done measurements as dormant items with what would settle each; reviving any of them needs a fresh owner decision. Nothing in this file should be read as licensing another run.

Taken 2026-08-24 in one sweep, so the cells are comparable with each other rather than assembled from sessions months apart.

**Provenance, common to every row.** Apple M5, macOS 26.5.2, rustc 1.96.0. Burn `0.22.0-pre.2` @ `2c06be35` + `patches/burn.patch`. `CUBECL_AUTOTUNE_LEVEL` unset (default bucketing). Instrument `BLAZE_BRANCH=single` — blaze-core's protocol in-process: cut points discovered by instrumenting a real run, the confirm gate proving each candidate genuinely differs before anything is timed, an equivalence fingerprint on every candidate, then 3 interleaved rounds with warm-up and sample counts derived per workload from a pilot. Band is **half the p5–p95 spread**, never min/max. *Fusion worth* is the unfused endpoint against Burn's own pick, so a positive number means refusing to fuse costs that much.

**Every cell below is FORWARD-ONLY, and that is now a scope statement rather than a coverage caveat.** These are properties of the forward graph on random weights, not of the architecture. A real training step changes the merge decision set itself — cnn 0 → 16 boundaries, mlp 5 → 51, attention 5–8 → 99 — and none of the winning plans here reproduces under autodiff. See *Real training workloads* above before quoting any row as a fact about training.

```
architecture   shape                     fusion    best plan      margin    band     SNR   verdict
                                          worth                 vs Burn
─────────────────────────────────────────────────────────────────────────────────────────────────
chain          b512 w4096 d48          +1525.69%  full fusion         —   14.33%   106×   FULL
cnn            b64 w64 c32 d3             +141%   full fusion         —        —      —   FULL (cited)
se             32×32×32×32 d4            +6.95%   full fusion         —    0.67%    10×   FULL  both axes
gn             32×32×64×64 d4 g8         +6.54%   full fusion         —    0.84%   7.8×   FULL  both axes
dws            32×64×64×64 c64 d6       +10.58%   full fusion         —    0.31%    34×   FULL  confirmed
dws            32×64×64×64 c65 d6        +7.75%   full fusion         —    2.10%   3.7×   FULL
mlp    w1024   b256 d8 e4                 +5.83%  full fusion         —    1.05%   5.6×   FULL
mlp    w1025   b256 d8 e4                −16.94%  no fusion     −16.94%    1.21%  14.1×   NONE
mlp    w2049   b256 d8 e4                 −5.19%  no fusion      −5.19%    1.17%   4.4×   PROVISIONAL ×6
                                          −5.21%  no fusion           —    5.31%   0.98×   see below
                                          −4.06%  no fusion      −4.06%    2.88%   1.4×
                                          −5.72%  no fusion      −5.72%    2.51%   2.3×
                                          −4.81%  no fusion           —    3.13%   1.5×
                                          −4.52%  no fusion      −4.52%    2.06%   2.2×
attention      b8 s256 d256 d4            +3.53%  intermediate   −4.22%    0.56%  7–17×   INTERMEDIATE (cited)
gemm   small   b1024 w512 d2              +9.62%  none resolved       —   10.25%   0.9×   UNCLASSIFIABLE
gemm   big     b1024 w2048 d8             +1.95%  [0 1][2]       −5.46%    4.91%   1.1×   PROVISIONAL
gemm   big r2  same, 6 rounds             −0.25%  [0 1][2]       −7.56%    7.22%   1.0×   PROVISIONAL
─── batch 1 — the ingredient decomposition, 2026-08-24 ─────────────────────────────────────
moe            b256 w1024 E4 e4 d4        −0.62%  [0][1 2 3]    −11.35%    2.34%   4.8×   INTERMEDIATE
moe    r2      same, 6 rounds                  —  [0][1][2 3]    −9.66%   14.99%   0.6×   medians agree, band polluted
moe    r3      same, 6 rounds                  —  [0][1 2][3]   −11.08%    1.12%   9.9×   INTERMEDIATE reproduced
qk             b8 s256 dim256 d8 e4       +8.69%  [0][1 2][3][4] −4.35%    3.25%   1.3×   PROVISIONAL intermediate
qk     r2      same, 3 rounds                  —  [0][1 2 3][4]  −4.24%   29.68%   0.1×   medians agree, band polluted
contrastive    b1024 w1024 emb768 d6      −3.25%  no fusion      −3.14%    1.68%   1.9×   NONE  worth screen 3.1×
lnseam         b4096 w4096 d48           +10.63%  full fusion         —    0.66%  16.1×   FULL  merge space exhausted
lngelu         b2048 w4096 d10           +19.16%  full fusion         —    1.50%  12.8×   FULL  both axes
─── the batch axis, item 0, mlp arm — Korch's collapse does not reproduce ──────────────────
mlp    w1024   b256 d8 e4  re-measure     +6.54%  full fusion         —    2.37%   2.8×   agrees with the +5.83% row
mlp    w1024   b512 d8 e4                +10.98%  full fusion         —    0.86%  12.8×   FULL
mlp    w1024   b1024 d8 e4               +14.41%  full fusion         —    2.34%   6.2×   FULL
mlp    w1024   b2048 d8 e4               +20.86%  full fusion         —    5.36%   3.9×   FULL
─── the batch axis, item 0, chain arm — same null, same direction ──────────────────────────
chain          b512 w4096 d48         +1197.56%  full fusion         —   60.05%  19.9×   FULL
chain          b1024 w4096 d48        +2359.92%  full fusion         —    3.62%   652×   FULL
chain          b2048 w4096 d48        +3733.12%  full fusion         —    0.19%  19765×  FULL
─── batch 2 — the moe expert-count sweep, 2026-08-24. ONE protocol, ONE session ────────────
    6 rounds, BLAZE_MEASURE_MS=800, machine quiet. The three cells are comparable with
    each other; they are NOT comparable with batch 1's 3-round moe rows.
moe    E=2   b256 w1024 e4 d4              —  intermediate   −6.87%    0.64%  10.7×   INTERMEDIATE
moe    E=4   b256 w1024 e4 d4              —  intermediate   −9.69%    1.22%   7.9×   INTERMEDIATE
moe    E=8   b256 w1024 e4 d4              —  intermediate  −11.43%    1.19%   9.6×   INTERMEDIATE
    every cell bit-identical; every cell's top three plans all cut b2; cut set {2,4,9}
    invariant across E. Baseline medians 144.4 / 293.8 / 595.3 ms, so total time is
    linear in E as the dense mixture intends, while the RELATIVE margin still climbs.
─── batch 2 — the DEPTH control at fixed E=4. PRELIMINARY, only one cell resolves ──────────
    depth grows total work and Linear count while holding sibling count fixed, so it is
    the separator for the E-sweep's confound. Contention returned mid-run; see below.
moe    d=2 E=4 b256 w1024 e4        —  intermediate  −10.60%    9.88%   1.1×   MARGINAL
moe    d=4 E=4 b256 w1024 e4        —  intermediate   −9.69%    1.22%   7.9×   (the E=4 cell)
moe    d=8 E=4 b256 w1024 e4        —  none resolved       —   21.71%     —    UNMEASURED
moe    d=2 retry, 10 rounds         —  none resolved       —   39.46%     —    UNMEASURED, load 16.9
─── batch 2 — qk re-resolved, and the pollution was contention ─────────────────────────────
qk             b8 s256 dim256 d8 e4   +8.69%  intermediate   −3.82%    0.99%   3.9×   INTERMEDIATE
qk     conf    same, 6 rounds 800ms        —  intermediate   −4.40%    0.25%  17.4×   INTERMEDIATE confirmed
    both chose [0][1 2 3][4] — refuse b2 + b11 — bit-identical. The framework's-pick
    arm, which threw 29.68% and 95.68% bands in batch 1, measured 0.27% and 0.21% here
    with NO protocol change other than a quiet machine.
─── batch 2 — the occupancy axis, lnseam. UNRESOLVED, and reported as such ─────────────────
    b×w held at 4.19M and every width a power of two, so total elements and ALIGNMENT are
    both constant and reduction extent is the only variable. Forced-plan screen, 6 rounds.
lnseam  w512   b8192 d12               −0.53%  —                   —   17.30%   0.0×   UNMEASURED
lnseam  w1024  b4096 d12              +11.16%  full fusion         —    3.70%   3.0×   FULL
lnseam  w2048  b2048 d12              +15.46%  full fusion         —   10.17%   1.5×   MARGINAL
lnseam  w4096  b1024 d12               +9.40%  —                   —   14.94%   0.6×   UNMEASURED
lnseam  w8192  b512  d12               +8.66%  —                   —   13.35%   0.6×   UNMEASURED
lnseam  w4096  b4096 d48 anchor       +11.98%  full fusion         —    6.22%   1.9×   reproduces the +10.63% row
```

**Two rows carry a polluted band and are kept rather than dropped, because dropping them would overstate the result.** `moe r2` and `qk r2` show baseline bands of 14.99% and 29.68% against candidate bands under 1% in the same run, which is the signature of one cold outlier in the framework's-pick arm rather than a genuinely noisy workload. Their medians agree with their siblings to within about a point, so they are evidence *for* the effect and *against* its resolution — and a table showing only the runs that resolved would read as three clean wins where the honest count is two.

**That pollution was diagnosed on 2026-08-24, and the answer is contention rather than anything about the workload.** `qk` was re-run at the same shape under the same protocol on a quiet machine and its framework's-pick arm measured a **0.27%** band where batch 1 recorded 29.68% — a 110× change in dispersion with no protocol change at all, and the confirmation run at 6 rounds reached 0.21%. The candidate arms were never the problem; the baseline arm is simply the one that happens to be rotating when a browser or a compile lands, and a single cold sample in a 6-sample median moves p5–p95 enormously while barely moving the median itself. That is exactly why the medians agreed all along.

The operational rule this settles: **an arm-asymmetric band is a contention signature, not a workload property, and it is worth re-running rather than re-designing.** If one arm shows a double-digit band while its siblings in the *same run* sit under 1%, do not reach for autotune levels or longer warm-ups — check what else is on the machine. `CUBECL_AUTOTUNE_LEVEL` was never touched in the re-run, so it can be excluded as the cause.

**The batch-axis block is a null, and its direction is the interesting part.** Korch (ASPLOS '24, §6.4) reports full fusion winning at batch 1 and losing 2.24× at batch 16 on a fusable subgraph, because codegen quality collapses as kernel complexity grows. On mlp@1024 the opposite happens, monotonically: fusion is worth +6.54%, +10.98%, +14.41% and +20.86% across a factor of eight in batch. Whatever TVM does at large shapes, CubeCL's fuser on Metal gets *better* value from fusion as these tensors grow, and no verdict flip is available on this axis for this architecture over this range. The b256 row is a re-measure of an existing cell and reproduces it (+6.54% against the recorded +5.83%, bands 2.37% and 1.05%), which is what licenses reading the other three as a trend rather than as drift.

**The two single-axis gaps were closed rather than left as caveats.** `lnseam`'s merge space was exhausted (3 candidates; the sole intermediate at +0.07% against a ±1.88% band, which is flat rather than merely unproven, and no-fusion 10.39% slower), and `lngelu` was swept on the ops-per-kernel axis, where it is monotonic — uncapped fastest at 1251.233 ms, then cap 2 +17.03%, cap 4 +4.96%, cap 8 +1.08%, cap 16 −0.15%. That ordering matters more than usual because `lngelu` is the cell defending the width claim against PyTorch #119611: a falsification test that resolved on one axis only would be weaker than the sentence it is meant to support.

**And `lnseam`'s two cut points are not where they look.** The screen found boundaries at 434 and 866, and the gap between them is exactly 432 — which is `op_count()`, nine operations per seam times forty-eight seams, one complete forward pass. So both boundaries sit at the seam between successive forward passes that the harness itself creates by running the graph repeatedly, and **within a pass containing ninety-six reductions Burn forms exactly zero merge boundaries.** Wave 5's sub-prediction from TVM's source — that norm ops carry no `TOpPattern` annotation, default to `kOpaque`, and therefore expose no internal fusion decision — is confirmed here in its strong form rather than its weak one. It is not "near-zero cuts at the seams"; it is none, and the two that exist are artefacts of measurement rather than features of the graph.

The chain arm says the same thing far more loudly: +1198%, +2360%, +3733% across the same factor of four, ending at a signal-to-noise ratio of roughly twenty thousand. Both arms were swept because a single architecture could not tell a null apart from a property of that architecture, and both moved the same way. **The honest summary is that the batch axis is not where a verdict flip lives on this backend, and that the mechanism Korch names either does not apply to CubeCL's fuser or does not bite below the shapes reachable on one M5.** The second possibility is the one that would revive this axis, and it needs a machine with more memory rather than more thought.

Two rows are **cited rather than re-measured**, and are marked so: the CNN and attention cells come from the v1 gate work (`070744d` and the root record), which took them under this same protocol at greater length than a classification pass would. Re-running settled cells to refresh a timestamp would spend GPU time to learn nothing.

**The ops-per-kernel axis, for the two architectures whose merge axis was too small to conclude from.** Cross-process, caps alternated round-robin with the order reversed on alternate rounds, median across 3 rounds, driven by `../../scripts/sweep-ops-per-kernel.sh`:

```
                uncapped      cap 2      cap 4      cap 8
se  w32 d4 c32  100.432 ms    +2.73%     +2.06%     +2.51%     uncapped wins — monotonic
gn  w64 d4 c32  167.111 ms    +3.27%     +2.60%     +4.33%     uncapped wins — monotonic
```

Neither has an interior optimum on either axis, which is what licenses calling them full fusion outright rather than "full fusion on the axis we searched".

## The training-regime class map — a separate table, deliberately

**Every cell in the forward-only matrix above is a property of the forward graph, never of the architecture — this table is what the distinction demands: a second, independently-owned class map for the training regime, not a blended column bolted onto the first.** The two regimes are measured under different instruments (bench single-run enumeration versus a live training loop with successive halving and sequential testing) and answer different questions; collapsing them into one table would let a reader treat a forward-only verdict as a training verdict, which is exactly the sign flip this project's own history shows is live. See *What autodiff changes* above for why the merge decision set itself grows under a backward pass (cnn 0 → 16 boundaries, mlp 5 → 51, attention 5–8 → 99), which is the mechanism behind every row disagreeing below.

```
architecture   shape        forward-only verdict   training-regime verdict   round   provenance
──────────────────────────────────────────────────────────────────────────────────────────────
cnn            —            FULL                   framework's plan held    1       579648b/6b31823
mlp @1025      b256 d8 e4   NONE                    framework's plan held    1       579648b/6b31823
attention@256  b8 s256 d4   INTERMEDIATE (−4.22%)   framework's plan held    1       579648b/6b31823
attention@257  b8 s256 d4   NONE (−28.74%)          INTERMEDIATE, verified   3       cc5d22f
                                                     bit-identical, 33.35
                                                     ms/step vs stock-none
                                                     35.07, stock-full 36.32
attention@258  b8 s256 d4   NONE (−16.51%)          full BEATS none         4       cc5d22f
                                                     (26.57 vs 27.31), then
                                                     INTERMEDIATE beats both
                                                     (26.04, settle 7077,
                                                     verified)
mlp @1026      b256 d8 e4   UNMEASURED (forward)     framework's plan held    4       cc5d22f
                                                     (defects to full, like
                                                     its width siblings)
mlp @513       b256 d8 e4   NO forward counterpart   FULL (30.9 vs 38.1)      5       8826258
mlp @1537      b256 d8 e4   NO forward counterpart   FULL (223.7 vs 331.9)    5       8826258
mlp @3073      b256 d8 e4   NO forward counterpart   FULL (1226.8 vs 1665.6)  5       8826258
attention@260  b8 s256 d4   NO forward counterpart   FULL (18.4 vs 19.8)      5       8826258
attention@516  b8 s256 d4   NO forward counterpart   FULL (50.1 vs 53.3)      5       8826258
contrastive    b1024 w1024  NONE (−3.25%)            FULL (53.4/53.8 vs       6       8826258
               emb768 d6                             62.4/59.1); planner then
                                                     KEPT the framework's plan
                                                     across 88 boundaries at a
                                                     198 s fee — gate correctly
                                                     NOT exercised
gemm           b1024 w512   UNCLASSIFIABLE           TIE — 5.92/5.66 vs        6       8826258
               d2           (own band)               6.51/5.70, bands 4.8-13.6%
                                                     swallow it. No planner run
moe            b256 w1024   INTERMEDIATE (−11.35%)   INTERMEDIATE, VERIFIED    6,7     8826258
               E4 e4 d4                              bit-identical, plans              /290c968
                                                     distinct. [0][1][rest],
                                                     settle 7957 TWICE, 122.63
                                                     /123.19 ms at 2.2% bands.
                                                     13.2% past best stock,
                                                     50.7% past worst
                                                     ** STRONGEST INTERMEDIATE **
gpt_mini       4 blk d256   NO forward counterpart   endpoints FULL (82.2/82.1 7       290c968
               s256 b8 8h   (superset of attn@256)   vs 104.5/104.7); planner
                                                     found an intermediate at
                                                     ~1% within-run, equivalence
                                                     INCONCLUSIVE — probes
                                                     dispatched identically
resnet_mini    b64 stages   NO forward counterpart   TIE — 184.5 vs 187.1,     7       290c968
               32-64-128    (cnn finds 0 cuts)       1.5% inside 1.1-2.2%
lstm_char      2L h256      NO forward counterpart   ** NO FUSION ** — 274.7/  7,7b    290c968
               s128 b16                              273.3 vs 352.9/351.8, 22%        /996b422
                                                     apart. Planner found it
                                                     live across 134 boundaries,
                                                     settle 2057/2047, VERIFIED
                                                     within rounding
autoencoder    b256         NO forward counterpart   WEAK CELL — leans full    7       290c968
               784-32-784   (no softmax anywhere)    (2.80/2.89 vs 3.29/4.03)
                                                     but 32-35% bands on a
                                                     2.8 ms step. Unclassified
```

**Read this table, not the forward-only one, for any claim about training.** Round 1's three cells are the ones the earlier "the planner keeps Burn's own plan on all three architectures" sentence described, and that sentence is now scoped to round 1 rather than stated as the project's standing training result — see *The headline reversed across four rounds* above.

**The map is COMPLETE at one architecture per class, as of round 7 (2026-08-25).** That is the owner's contingency rule satisfied, on the last candidate of the last round:

```
intermediate   moe (strongest, 13.2%) · attention@257 · attention@258
no fusion      lstm_char — the class's ONLY witness under a backward pass
full           mlp family · attention@260/384/516 · cnn · contrastive · gpt_mini endpoints
tie            gemm · resnet_mini            weak cell (unclassified)   autoencoder
```

**Three readings of this table that are wrong, and are easy to reach.** First, the five round-5 rows are **not defections** — they have no forward-only counterpart, so they extend the full class rather than reversing anything; the defection count is six and it is exactly the six forward-only no-fusion members. Second, a `NO forward counterpart` cell is not a gap in the evidence, it is a statement that the two regimes measured different repertoires; `resnet_mini` cannot have one because the bench's plain CNN discovers zero merge boundaries. Third, `gpt_mini` is a **superset** of the measured attention cell rather than a re-measurement of it — a full transformer block wrapping that core — so its verdict is not attention@256's verdict.

## A boundary id is a stream position, and "b2" is the Linear epilogue seam in every graph that has a Linear

Measured 2026-08-24 (batch 2, unit 1), and it converts batch 1's headline from a result into a mechanism. It also retires a reading nobody had tested.

**What a boundary id is.** `note_merge_accepted` in `patches/burn.patch` computes `boundary = max(position_a, position_b)`, where a position is `Block::position()` — which returns `start_pos`, the block's **start position in the relative execution stream**. So a boundary id is not a name for a place in the model. It is an integer offset into a stream segment, and *the counter restarts at zero on every segment*. Two consequences follow, and both matter:

- **The same id means different operations in different segments of one graph.** In `moe`, position 4 is `NumericFloat::Sub` inside the gate softmax and `NumericFloat::Mul` in the expert-join segments. Reading "b4" as one graph location is wrong.
- **A veto is keyed on the position alone, so it applies to every segment at once.** Vetoing b2 in `moe` refuses that merge in the gate segment *and* in all `experts` expert bodies. This is a feature — it is what makes the cut scale with fan-out — but it means a cut is a *class* of decisions, never a single one.

**How to read the map yourself, with no patch and no rebuild.** Burn's own logger already prints position and op kind: `[fusion.logger] level = "full"`, `stdout = true` emits `[stream] op {position} {op_kind}` for every registration. Run it with `BLAZE_LOG_MERGES=1` on `BLAZE_BRANCH=smoke` and both streams interleave, so each merge can be attributed to the segment it fired in. Untimed, so it is safe under contention, and it costs one short forward run:

```
printf '[fusion.logger]\nstdout = true\nlevel = "full"\n' > burn.toml
BLAZE_NETWORK=moe BLAZE_BRANCH=smoke BLAZE_STEPS=2 BLAZE_LOG_MERGES=1 \
  ./target/release/blaze-bench 2>&1 | grep -E '\[stream\] op |BLAZE_MERGE'
printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml   # RESTORE — see below
```

**That last line is not tidiness.** `burn.toml` is tracked, shared mutable state, and this recipe leaves it at `level = "full"`. This folder's own traps record that logging inside a timed region moved a median from 0.4886 ms to 0.6828 ms and took the band from 8.5% to 22.5%. The driver scripts all rewrite `burn.toml` to `disabled` before they run, so they protect themselves — the exposure is a **manual** timed invocation (`BLAZE_BRANCH=forced`, `single`, …) typed straight after following this recipe, which would silently measure the logger. Restore it in the same breath.

**What position 2 actually is.** Burn lowers every `Linear` to the same triple, which is why the id recurs across unrelated architectures:

```
  pos 0   Float::Matmul        the matmul
  pos 1   BaseFloat::Reshape   the bias, reshaped for broadcast
  pos 2   NumericFloat::Add    the bias add          <-- b2 cuts HERE
```

Counting distinct op kinds per position across a whole smoke run, `NumericFloat::Add` is the dominant occupant of position 2 in every graph measured: moe 13/16 segments, qk 11/17, contrastive 8/11, mlp 8/10, attention 7/13. So **b2 = "do not fuse a matmul with its bias-add epilogue"**, and it recurs everywhere for the mundane reason that every one of these graphs contains `Linear` layers.

**The three readings this kills.** The brief that commissioned the attribution offered three candidates for moe's winning cut, and the measurement rejects all three:

```
proposed             verdict
the gate softmax     NO. The gate segment is Matmul, Reshape, Add, MaxDim, Sub,
                     Exp, SumDim, Div — and the ONLY boundary inside it is at 2,
                     the bias add. Burn forms NO merge boundary anywhere in the
                     softmax itself, so the reduction is not a decision point here
the expert fan-out   NO, that is b4 — Slice the gate column (pos 3), broadcast-
join                 Mul it into the expert output (pos 4). A real boundary, and
                     not the one the winner cuts
a generic first-     NO, and this is the important one. It is generic, but it is
block artefact       not an artefact: it is a real, identical, structural decision
                     present in every graph here. Being generic is what makes it
                     worth knowing, not what makes it uninteresting
```

**moe's full cut set, attributed.** Three boundaries, `{2, 4, 9}`, and the set is invariant at E=2, E=4 and E=8 — the fan-out multiplies the work behind each cut without adding cuts:

```
  b2   matmul | bias-add          the Linear epilogue seam. THE WINNER cuts here
  b4   expert output | gate-weight multiply     the weighted join
  b9   accumulation tail | trailing Drop seam
```

**The intermediate column does NOT share one mechanism, and attention is the odd one out.** `moe` and `qk` both win by cutting b2, and both have `NumericFloat::Add` dominating position 2, so the attribution transfers between them. Attention does not join them. Dumped at the v1 gate shape (`b8 s256 dim256 d4`) it exposes seven boundaries `{1,…,7}`, matching its recorded 5–8, but its winning positions are *heterogeneous across segments*: position 4 splits `Float::Matmul` 3×, `NumericFloat::Add` 3×, `BaseFloat::Reshape` 2×, `NumericFloat::MaxDim` 1×, and position 5 has no occupant above 4×. There is no dominant op to name, so **attention's b4+b5 win remains unattributed** and must not be described as the same seam. Saying the column has one mechanism would be exactly the over-reach the GNN retraction exists to prevent. Attributing attention needs its own unit, and it is the obvious first item of any batch that wants to unify the column.

**The expert sweep's own confound, named rather than buried.** Expert count moves two things at once: the number of sibling branches, and the total amount of work (baselines run 144 → 294 → 595 ms). So "margin rises with fan-out" and "margin rises with workload size, or simply with Linear count" are not yet separated by this sweep alone. The separator is cheap and config-only: sweep `BLAZE_DEPTH` at fixed `BLAZE_EXPERTS`, which grows total work and Linear count while holding sibling width constant. If depth raises the margin the same way, the mechanism is "more Linear epilogues" and the fan-out reading is wrong; if it does not, fan-out survives. That run was attempted the same day and is **preliminary**: only the depth-2 cell produced a number (−10.60%) and it resolved at just 1.1×, depth-8 came back unmeasured at a 21.71% band, and a higher-round retry landed at a 39.46% band under a load average of 16.9. It is recorded in the table as preliminary rather than dropped, because of what the one cell it did produce implies.

**The accidental pairwise control is the interesting part, and it points away from Linear count.** Both sweeps move the number of `Linear` layers, and at two points they move it to nearly the same place:

```
                    siblings   Linears/graph   margin    resolution
E=2, depth 4            2            20        −6.87%     10.7×
E=4, depth 2            4            18       −10.60%      1.1×
```

Linear count is held essentially constant while sibling count doubles, and the margin rises by about half. Under the "more Linear epilogues" reading those two cells should agree; they do not. Read across the full sweeps the divergence is sharper still — Linear count runs 20 → 36 → 68 with the margin *rising* (6.87 → 9.69 → 11.43), and 18 → 36 → 72 with the margin *flat or falling* (10.60 → 9.69 → unmeasured). Nearly identical counts, opposite trends.

Two cautions, because this is one marginal cell carrying a lot. The 1.1× resolution on the E=4/d=2 cell means it is suggestive and not established, and the comparison should be re-run on a quiet machine before anything rests on it. And the workload-size reading dies more cleanly than the Linear-count one: the d=2 cell runs at 78 ms against E=2's 144 ms, so the *smaller* workload produced the *larger* margin, which is the opposite of what "bigger workloads show bigger margins" predicts.

So the standing is: the gate is excluded outright, workload size is excluded on the direction of the d=2 cell, and fan-out is favoured over Linear count by a control that has not yet resolved. What the sweep settles regardless is the gate — and the reason needs stating precisely, because the loose version of it is false. The gate's cost is **not** independent of E: its `Linear` is `width → experts`, so its work grows linearly in E like everything else. What is constant is its *fraction*. The gate grows as `batch × width × E` while the expert bodies grow as `batch × width² × expansion × E`, so the gate holds a fixed share of the total — about 0.5M multiply-adds against roughly 4×10⁹ per expert at these shapes, four orders of magnitude down. A term holding a constant, negligible fraction cannot produce a margin that climbs from 6.87% to 11.43%, whichever way its absolute cost moves.

**That the softmax forms no boundary is a finding against this workload's own build rationale.** `moe_gate/` was built to pose "a matmul-sandwiched softmax outside attention", on the reading that attention's interior win comes from a reduction sitting between two matmuls. The gate softmax is indeed matmul-sandwiched here — and Burn's merge machinery declines to make any decision inside it, so that mechanism cannot be what moe's win is made of. The win is real and it is somewhere else.

**And the same standard has to be applied to this section's own remaining attributions, which is where it was first missed.** An independent review pointed out that this section named `b6` as `MaxDim`, `b7` as `Sub` and `b9` as a "trailing Drop seam" using exactly the reasoning it had just disqualified — reading a single occurrence as if it were the id's meaning. Counted properly, `MaxDim` holds position 6 in 1 segment of 6 (the modal occupant is `Reshape`, 2 of 6), `Sub` holds position 7 in 1 of 5, and `Drop` holds position 9 in 1 of 6. Against b2's 54–81% those are not attributions at all.

So the honest statement is narrower: **b2 is the only cut id in this repository that has been attributed to an operation**, because it is the only one whose dominance was actually counted and found overwhelming. Every other id named here — b4, b6, b7, b9 — is a decision point whose membership varies by segment and which has not been characterised. The b4 gloss above ("the weighted join") survives only as a description of the segment the merge log showed it firing in, not as a claim about the id.

The general rule, which is the transferable part: **the discovery that an id is a class of decisions applies to your own sentences too.** Having established that ids are segment-dependent, do not then use one as a name. Count the dominance or do not attribute.

## The width sweep — and why "parity" is the wrong word for it

**Different instrument, so a separate table.** These rows come from `../../scripts/measure-fusion-worth.sh`, a forced-plan screen: two fixed plans alternated across processes, no enumeration and no selection. It answers only *what is fusion worth on this shape*, which is the cheap question the classification table pays a full plan search to answer as a side effect. Rows here are **not** interchangeable with rows above, because a number taken under a different protocol cannot be compared with one taken under this one. Same machine, same revision, band still half the p5–p95 spread, 12 rounds unless noted.

```
architecture   width   8 |  ?   2ⁿ ?     fusion worth    band     SNR   verdict
──────────────────────────────────────────────────────────────────────────────────
attention        256    yes      yes           +3.90%   0.13%   30.5×   FULL FUSION
attention        257     no       no          −28.74%   0.29%   99.7×   no fusion
attention        257     no       no          −28.88%   0.50%   58.1×   no fusion  (reproduction)
attention        258     no       no          −16.51%   0.26%   62.5×   no fusion
attention        384    yes       no           −7.97%   0.42%   19.2×   no fusion
mlp             1024    yes      yes           +6.67%   1.35%    5.0×   FULL FUSION
mlp             1025     no       no          −15.51%   5.03%    3.1×   no fusion
mlp             1026     no       no           −3.07%   4.65%    0.7×   UNMEASURED
mlp             1026     no       no           −2.67%   3.25%    0.8×   UNMEASURED  (20 rounds)
mlp             1032    yes       no           +3.61%   0.27%   13.5×   FULL FUSION
```

Attention is `b8 s256 d4`; mlp is `b256 d8 e4`. Both odd-width shapes passed `BLAZE_BRANCH=smoke` before any of this was believed — `finite=true` with the right value counts (526336 = 8×256×257, 528384 = 8×256×258) — because a shape that quietly produces garbage still yields a respectable median and a tight band.

**The headline: the effect exists outside the MLP, and it is larger there than in the MLP.** Attention flips from full fusion to no fusion between width 256 and 257, at −28.74% and −28.88% on two independent runs, at 58–100× signal-to-noise. That is nearly twice the magnitude of the MLP's own flip and far better resolved than anything else in this project.

**But "parity" does not survive as the explanation, in either architecture, and the word should stop being used.** Two controls kill it:

- Attention at **258** is *even* and still loses fusion, at −16.51% and 62.5×. If the mechanism were odd-versus-even, 258 would return to 256's behaviour. It does not come close.
- The MLP at **1026** is *even* and does not return to 1024's behaviour either. That row is unmeasured in its own right (0.7× and 0.8× on two attempts), but the comparison that matters is resolved: 1024 sits at +6.67% and 1026 at about −2.9%, a gap of roughly 9.5 percentage points against bands of 1.35% and 3.25%. Whatever 1026 is, it is not 1024.

**Alignment explains the MLP, and `mlp @ 1032` is the row that confirms it positively rather than by elimination.** 1032 is even, is *not* a power of two, and *is* divisible by 8 — and it behaves like 1024, at +3.61% and 13.5×. So the MLP's governing variable is neither parity nor power-of-two-ness but divisibility of the matmul's inner dimension by the vector width. Every MLP row is consistent: 1024 and 1032 are divisible by 8 and want fusion; 1025, 1026 and 2049 are not and do not.

That reading has independent external support the project had already gathered and not yet connected to a measurement. NVIDIA's GEMM guide, quoted in `src/networks/CLAUDE.md`, states that among values of K not divisible by 8, even values still compute faster than odd ones — which is precisely the second-order pattern here, since attention's 258 (even, unaligned) beats its 257 (odd, unaligned) in *both* plans, 27.98 against 47.99 ms fused and 23.36 against 34.13 ms unfused.

**Alignment does not explain attention, and that is the honest limit of the finding.** `attention @ 384` is divisible by 8 — divisible by 128, in fact — and still puts no fusion ahead by 7.97% at 19.2×. Among the four attention widths measured, only 256 makes fusion pay, and 256 is also the width at which `dim` happens to equal `seq`. Whether that coincidence is the mechanism is untested and is written here as a hypothesis, not a result.

So the claim this table supports is two claims, and they should be written separately:

```
well supported    a matmul-dominated residual MLP flips fusion category on the
                  ALIGNMENT of the matmul's inner dimension — 4 rows, both
                  directions, aligned non-power-of-two included, 3.1-13.5×

open              attention is at least as shape-sensitive and by a mechanism
                  alignment does not capture — 256 pays, 257/258/384 do not,
                  all resolved at 19-100×. No rule tested so far fits all four
```

The trap for whoever writes this up: the attention numbers are the most dramatic in the project and the most likely to be over-claimed. They establish extreme shape sensitivity, which is itself a strong argument for measuring rather than assuming — and they do **not** establish a parity law, an alignment law, or any rule that would let someone predict the category from the width without running it.

### How to read the three verdicts that are not a category

- **UNCLASSIFIABLE** — fusion's own worth is inside the noise band, so no plan comparison on that shape means anything. `gemm` at `b1024 × w512 × d2` runs in 3.5 ms with a ±10.25% band; its +9.62% fusion worth is *smaller than its own measurement error*. The renderer reports the no-winner outcome as "the framework's own plan held", which is indistinguishable from a settled full-fusion verdict at a glance, so this distinction is drawn by the reader and by this table — never by the tool.
- **PROVISIONAL** — a winner appeared but did not clear the bar. `gemm` at the larger shape produced 5.46% and then 7.56% on re-run, picking the *same* cut both times, which is genuinely suggestive; but the signal-to-noise never exceeded 1.1× and the fusion envelope is still inside the band. This project has already had three "wins" at 1.2–1.8% evaporate on reproduction, and a reproduced direction at 1.0× SNR is not a fourth data point, it is the same class of claim.
- **both axes** — the merge axis alone was searched on a graph exposing one cut point, which is a comparison of two plans rather than a search. The verdict was only taken after the ops axis agreed.
- **PROVISIONAL ×6** — reserved for `mlp @ 2049`, and it is a different shape of provisional from `gemm`'s. Six runs at the same shape now put no-fusion fastest **every time**, at −5.19%, −5.21%, −4.06%, −5.72%, −4.81% and −4.52%. The bands came back at 1.17%, 5.31%, 2.88%, 2.51%, 3.13% and 2.06%, so the effect cleared its own band decisively in exactly one run of six and sat inside it in another.

  **The prediction attached to this row in its previous form came true, and it is worth recording that it did.** The earlier entry said the point estimate almost certainly would not move. Across three further runs it did not: the six estimates span −4.06% to −5.72% with a median of −5.00%, a spread of 1.7 percentage points on a quantity around 5%. What did not arrive is the resolution — three more runs produced 2.3×, 1.5× and 2.2× signal-to-noise, none reaching the 3× bar.

  So the two halves of this cell now have genuinely different standing, and collapsing them is what the ×6 notation exists to prevent. **The direction is settled**: six independent runs agreeing on a sign is not something a null effect produces at any comfortable rate. **The magnitude is well constrained** at roughly −5%. **The per-run resolution is not settled**, and after six attempts the honest conclusion is that this is a property of the shape rather than bad luck — which is the second of the two outcomes this re-measurement was allowed to reach.

  **The reading that follows is that the effect at 2049 is genuinely smaller than at 1025, not merely harder to see.** At 1025 the effect is −16.94% at 14.1×; at 2049 it is about −5.00% against a band floor near 2%. That is a 3.4× smaller effect measured with a band that never got below 1.17%, which is arithmetically most of the story — the same instrument that resolves 1025 trivially is working near its floor at 2049. Recording it as "smaller effect, same direction" is a stronger and more defensible claim than either "settled" or "unproven".

  **The two-column flipper claim does not depend on this row**: that rests on 1024 (+5.83%, 5.6×) against 1025 (−16.94%, 14.1×), both clean, and both remain settled — and both were re-confirmed on 2026-08-24 through the fusion-worth screen at +6.67% (5.0×) and −15.51% (3.1×).

  What would still settle the resolution: runs on a machine with nothing else rendering. The three added on 2026-08-24 were taken after the offending GUI process had gone but with other user applications still up at ~27% CPU, so "genuinely idle" was approached and not reached, and the bands landed near 2% rather than near the 1.17% the one clean run achieved.

**The band is a function of workload size, and that governs which shapes can decide anything.** Per-sample dispersion is roughly fixed while the quantity being measured is not, so the same GroupNorm tower measured ±3.04% at 15.8 ms and ±0.84% at 166.6 ms. A workload under ~50 ms cannot resolve the 4% effects this project exists to find. Size the shape up before concluding a null.

**Contention is part of provenance, and it moves the band rather than the medians.** The `dws` row was measured twice, identically, once while another agent was compiling on the same machine and once with the machine idle:

```
              median (full)   median (unfused)   band     fusion worth   SNR
contended        253.462 ms         279.385 ms   3.93%         +10.23%   2.6×
idle             252.698 ms         279.441 ms   0.31%         +10.58%    34×
```

The medians agree to within 0.3%. The **band collapsed by 13×**, which is the whole effect — and it is why the same verdict was a marginal call in one run and decisive in the other. A contended run does not produce wrong numbers, it produces numbers that cannot decide anything at the scale this project works at, and the failure is silent because the medians look perfectly reasonable.

The chain row's ±14.33% band is contended and is quoted anyway, because its effect is +1525% and no plausible contention reaches that. Every row whose decision turns on a margin under about 5% was taken with the machine otherwise idle, and `dws` is marked *confirmed* because it was taken both ways and agreed.

## Planned work

- **✓ CLASSIFIED — `se`, `gn`, `dws` and `gemm` were all measured on 2026-08-24**, and three of the four now sit in `known_conclusions()`. The classification table above owns the numbers; `networks/CLAUDE.md` owns what the verdicts cost the research packet's predictions. What did **not** happen is the thing that motivated the sweep: the *intermediate* row still has one member, because all three reduce-then-broadcast candidates landed in full fusion.
- **The `gemm` shape hunt, if the intermediate row is ever worth another attempt through it.** Two shapes were tried and neither classified: `b1024 w512 d2` has a fusion envelope inside its own band, and `b1024 w2048 d8` produced a reproducible winning cut at an irreducible ~1.0× signal-to-noise. The open question is whether a shape exists where this graph is matmul-dominated enough to keep its 21.5% mechanism and large enough to resolve it — those two pull in opposite directions, which is why it is recorded as an open question rather than as a run to schedule. Anyone picking it up should read the fusion-worth row first and stop if it is inside the band.
- **The mlp unfused-rate anomaly, parked rather than claimed.** Blaze's settled unfused rate on mlp1025 (~85 ms/step marginal) looks *faster* than stock's `max_explorations=0` path (97.7 ms flat), possibly the hard-disable avoiding config-path overhead. Needs alternating runs before it is anything. Reopens the moment a branch-2 mlp number is quoted anywhere, because the arms may not be measuring the same thing.
- **Five settled architectures are absent from `known_conclusions()`, and the branch's coverage has quietly fallen behind the repertoire.** `lnseam` (full, 16.1×), `lngelu` (full, 12.8×), `contrastive` (none, 1.9×), `moe` (intermediate, 9.9× on its reproduction) and `qk` (intermediate, 17.4×) all carry settled categories in the table above and none appears in `comparisons/explore_adaptive_selection.rs:47`, which still holds seven. The invariant that governs entry is *settled category*, and all five clear it. This is a source edit rather than a documentation one, so it is recorded here at execution granularity: add five `ExpectedOutcome` entries carrying each verdict **and the exact shape it was taken at** — `moe` and `qk` must carry their batch-2 shapes and round counts, not batch 1's polluted rows, and `lnseam` must carry the anchor shape rather than an occupancy-sweep cell. Then run `BLAZE_BRANCH=selection` on a quiet machine and expect twelve reproductions rather than seven. A failure on any of the five implicates the expectation plumbing before the measurement, since all five were measured through `run_one`.
- **✓ `src/training/` has its own `CLAUDE.md`**, and it owns the folder's planned work. As of 2026-08-24 that queue read: running the 27-run protocol, answering why the forward-only wins do not reproduce, exercising the equivalence gate under autodiff, and the MLP's unexplained ±45.2% window band. **That flag is discharged as of 2026-08-25**: `src/training/CLAUDE.md` was re-read and corrected in the same pass that wrote this line, so the pointer is now a pointer rather than a warning. Its queue's second and third items are answered — the forward-only no-fusion wins on attention@257/258 reproduce under training, and the equivalence gate has since fired VERIFIED on moe and lstm_char as well as on both attention shapes. Two items on that queue remain genuinely open and are worth knowing before opening it: the MLP's unexplained ±45.2% window band, and `autoencoder`'s softmax-free backward graph, which ran in round 7 but at 32-35% bands on a 2.8 ms step and therefore measured nothing.
- **✓ THE 27-RUN PROTOCOL RAN — `12311d9`, the night block of 2026-08-25.** 3 architectures × 3 arms × 3 repeats landed as raw records, alongside the class screens and both ops-per-kernel cap sweeps — this bullet previously said the protocol had not been run at all, which was true only of the smoke-plus-single-arm state that predated that commit. What remains open, and is not the same claim: whether every one of the 27 runs individually resolved past its own noise band (rounds 3–4 record at least one thermally-contaminated block, the cap-4 confirmation, as inconclusive rather than clean), and whether the fee figures specifically have had their alternating-repeat treatment — `--full` still exists and still rotates arm order for that reason, and a fresh read of the raw `results/` records against this file's summary numbers is the way to close this out rather than re-running the protocol.
- **Structured per-iteration records.** Still not shipped, and now partly superseded: `forced` emits one `RESULT` line and `adaptive` one `TOTAL` line, which is all the driver scripts consume. What is missing is per-iteration output for distribution analysis after the fact — worth doing only when a claim needs the shape of a distribution rather than its median.
- **Restructure plan, recorded rather than executed: this file has outgrown one reading.** The mechanical survey (`droid-survey2.txt`) flags this file at 84.6k characters, 4.2× a one-reading size. The threshold is genuinely crossed — the file divides cleanly into topically distinct sections that a reader would seek separately rather than together: the branch taxonomy and environment surface, the classification table and its per-architecture measurement narrative (the boundary-attribution section, the width-sweep section, the ops-per-kernel sweep), the real-training-workloads section, the traps list, and the decision-record-style "planned work" queue. A natural split follows that seam — `CLAUDE.md` keeping purpose/map/branches/environment/traps/current-state/planned-work, with the classification table, its attribution narrative and the training section each moving to their own file (or the classification material moving under a `classification/` or similar subfolder carrying its own `CLAUDE.md`). This has **not** been enumerated to the point of execution: the reference surface is not yet counted (this file is cited by path and section from the root `CLAUDE.md`, `crates/CLAUDE.md`, `comparisons/CLAUDE.md`, `networks/CLAUDE.md`, and possibly `training/CLAUDE.md` and `blaze-baseline/CLAUDE.md`, several by line number rather than by section name, which means every citation would need re-pointing rather than merely surviving a move). The gate that stopped this run from doing the split: this run's scope is limited to correcting stale claims across a fixed set of files under an explicit instruction not to restructure tonight — the enumeration and the split are recorded here as a plan for a future pass with the reference-surface sweep as its first leaf, not attempted partially.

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
blaze-baseline    ── the stock arm. Shares this crate's networks/ AND training/ BY
                     SOURCE via #[path], so the operation graph and the training
                     loop are both identical by construction. Its burn feature
                     list must mirror this crate's exactly
vendor/burn-blaze ── the patched checkout this crate's path deps resolve against
scripts/          ── the driver scripts for branches 1, 2 and 4; see
                     comparisons/CLAUDE.md and scripts/CLAUDE.md
```

`crates/CLAUDE.md` owns the boundaries between the five crates and the workspace mechanics that keep `blaze-baseline` out of the workspace. The root `CLAUDE.md` owns every result number and the project's decision record.
