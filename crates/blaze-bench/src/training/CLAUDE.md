# training — the real workloads, and the project's only backward pass

Everything else in this repository measures **forward graphs on random weights**. This folder is the other thing: three models that train, on real datasets, with cross-entropy, Adam and gradients, so the planner can be judged inside the loop it advertises itself as living in rather than inside a benchmark harness.

That distinction is the folder's whole reason to exist, and it is not a detail of degree. The root `CLAUDE.md` has carried *"forward-only covers roughly a third of a training step"* as a caveat since the first session. The first measurement taken here showed the caveat was understated: a forward-only verdict does not transfer to a training step even in its **sign**.

---

## The constraint that shapes every file here

**This entire tree is compiled into two different binaries, against two different Burns.**

```
crates/blaze-bench       ──▶  vendor/burn-blaze   (pinned + patches/burn.patch)
crates/blaze-baseline    ──▶  vendor/burn-stock   (pinned, pristine)
        │
        └─ #[path = "../../blaze-bench/src/training/mod.rs"] mod training;
```

Two crates named `burn` at different paths cannot coexist in one dependency graph, so the stock arm is a separate binary. Sharing the training code **by source** is what makes the two arms the same program: if the models, the data order or the loop differed at all, every comparison between them would be meaningless while still looking perfectly reasonable.

So the binding rule, which every file here obeys and which a later edit is most likely to break:

> **Nothing under `training/` may reference `blaze-core`, `blaze-burn`, `burn_fusion`, or anything the patch adds.** Pristine Burn has none of them, and an import lands as a compile error in a crate nobody was building at the time.

The planner reaches the loop through exactly one seam — the `TrainingObserver` trait in `run_hand_rolled_training_loop.rs`. `blaze-bench` passes `comparisons::train_real_workload::AdaptivePlannerObserver`; `blaze-baseline` passes `StockArmObserver`, which does nothing. Neither binary's copy of the loop differs by a line.

**The evidence that this works is in the numbers.** On all three architectures the loss trajectory agrees across `stock_full`, `stock_none` and `blaze_adaptive` — `cnn 2.3197 → 2.2182`, `mlp 2.3512 → 0.3230`, `attention 4.1693 → 3.7835` over twenty steps — and on the MLP and the language model it is identical to all six decimal places the trace records. Three processes, two binaries, two Burn checkouts, one set of numbers. And the one place it is *not* exactly identical is the detail that makes it evidence rather than coincidence: on the CNN, `stock_full` and `blaze_adaptive` — the two arms running the same fusion plan — agree to every digit the trace records, while `stock_none` differs in the seventh significant figure (`2.319740` against `2.319741`). That is the f32 accumulation-order signature of running without fusion, the same ~1e-7 relative difference this project already recorded for the unfused endpoint. The trajectory is identical wherever the plan is identical and diverges at machine epsilon exactly where the plan differs, which is what a correct shared-source arrangement should look like. If the seed, the sampler, the model or the batch order ever drift apart, this identity is what breaks first and it breaks by orders of magnitude rather than in the last digit.

---

## The map

```
training/
├─ CLAUDE.md                          this file
├─ mod.rs                             the module doc carrying the shared-source rule,
│                                     and `run_training_job` — the assembly both
│                                     binaries call, so neither can drift in a detail
│                                     nobody would notice
├─ parse_training_arguments.rs        the CLI both binaries share: `--train`,
│                                     `--steps`, `--window-seconds`, `--trace`,
│                                     `--arm`, `--repeat`, `--smoke`, `--lr`,
│                                     `--seed`, `--data-dir`. Knows nothing but
│                                     strings, which is what lets it be tested with
│                                     no GPU. 10 unit tests
├─ load_real_datasets.rs              MNIST through Burn's own `MnistDataset`,
│                                     tiny-Shakespeare from `data/`, and the
│                                     `DeterministicSampler` that makes both arms
│                                     draw the same examples. 8 unit tests
├─ define_real_training_models.rs     the ten `#[derive(Module)]` models and the
│                                     causal mask. The three no-fusion-hunt
│                                     bodies are TRANSCRIBED from `networks/`,
│                                     not reinvented; the four production-round
│                                     ones are real architectures. 2 unit tests
├─ build_trainable_workloads.rs       one training step per architecture, the
│                                     verification probe, and the shapes that hold
│                                     each workload inside its measured cell
├─ run_hand_rolled_training_loop.rs   the loop, the two-phase run shape, the
│                                     stability rule and the `TrainingObserver`
│                                     seam. 5 unit tests
├─ schedule_learning_rate.rs          cosine-with-warmup and step decay. The rate
│                                     is a PURE FUNCTION OF THE STEP INDEX, never
│                                     of the run's length — see the production
│                                     round below for why. 8 unit tests
└─ write_training_trace.rs            JSON Lines, hand-rolled. 6 unit tests
```

`comparisons/train_real_workload.rs` is the Blaze-side half and deliberately lives outside this folder, because it is the one piece the baseline cannot compile.

---

## The three workloads, and why each shape is load-bearing

Each mirrors a cell this project has already classified forward-only, so the fusion categories stay comparable.

| | shape | category, forward-only |
|---|---|---|
| `cnn` | MNIST, batch 64, 32 channels, depth **2** | full fusion — zero merge boundaries |
| `mlp` | MNIST flattened, batch 256, width **1025**, depth 8, expansion 4 | no fusion — −19% |
| `attention` | tiny-Shakespeare, batch 8, seq 256, dim 256, 4 blocks, 65-char vocab | intermediate — −4.22% |
| `contrastive` | MNIST, batch **1024**, width 1024, embed 768, depth 6 | none — −3.14% at 1.9× |
| `gemm` | MNIST, batch 1024, width **512**, depth 2 | **unclassifiable** — envelope inside its own band |
| `moe` | MNIST, batch 256, width 1024, **E4**, expansion 4, depth 4 | intermediate — −11.35% at 4.8× |

The last three were added on 2026-08-25 under the owner's contingency rule: all three of the founding set kept Burn's own plan under training, so the hunt continues with **genuinely different architectures** rather than further shape variants of the two that failed.

Six of those numbers will look like typos to a later reader and none of them is.

**Every shape in that table is the cell its graph was MEASURED at forward-only, and none of them is a tuning knob.** Comparability with those classifications is the entire reason the last three workloads exist. Changing `CONTRASTIVE_EMBED`, `GEMM_WIDTH`, `MOE_EXPERTS` or any of their siblings moves the workload off the cell whose verdict it is being compared against, and nothing anywhere would report that it had happened — the same failure `RESIDUAL_WIDTH = 1025` already carries, one row up.

**All three new workloads are MNIST classifiers, and for the mixture that is a fidelity decision rather than convenience.** Every one of their bodies is `[batch, width] -> [batch, width]`, so an MNIST classifier wraps it in exactly two matmuls — an input embedding and a linear head — around a body of tens of GFLOPs. The mixture was offered a character language model as an alternative and does not take it: its body is two-dimensional, so a sequence model would have to fold `[batch, seq, width]` down to `[batch * seq, width]`, and the folded batch is what the measured cell fixes at 256. A char-LM at seq 256 would run the body at batch **2048** and stop being the cell that was measured.

**`contrastive`'s batch is load-bearing beyond cost.** Its similarity matrix is `[batch, batch]`, so batch is the only quadratic term in the shape, and its reduction is over **dim 1 of a square matrix** — the batch axis — so every sample's weights are a distribution over the whole batch rather than over a sequence. That is the property the family exists to pose, and it is why batch 1024 is transcribed rather than reduced to something cheaper.

**Width 1025 is the alignment finding, not "an odd width".** The residual MLP refuses fusion at 1025 and wants it at 1024, and the falsification run of 2026-08-24 established the axis is alignment rather than oddness — 1032 is non-power-of-two, aligned, and behaves like 1024. Rounding this width moves the model out of the no-fusion category into the full-fusion one, and nothing anywhere would report that it had happened.

**Depth 2, not the bench cell's 3.** Pooling halves each spatial dimension and MNIST is 28×28 against the bench cell's 64×64, so a third block would pool a 7×7 map. `max_useful_pooling_depth` computes it; a unit test pins the arithmetic, because getting it wrong surfaces only as a shape panic at the first step.

**The language model's attention is causal and the bench's is not.** This is a real divergence, stated rather than buried: a next-character objective over bidirectional attention lets position *i* read the input at *i+1*, which is its own target — the loss collapses toward zero and *"a real gradient step is happening"* becomes trivially, falsely passable. The mask is an additive `[batch, seq, seq]` tensor, so **this graph is a slight superset of `networks/attention/`**, carrying one extra elementwise add per block. Any comparison between the two carries that caveat.

The residual block here is a **copy** of `networks/mlp/`'s, not an import. Its `new` and `forward` are private there, and widening them would change visibility on a file every measured classification in this project depends on, to serve a consumer that did not exist when those numbers were taken. The two blocks are free to diverge: one is a timing topology, the other is a thing that learns.

---

## The run shape: a fee and a rate, measured separately

```
total(N) = fee  +  settled_rate × N
           ^^^     ^^^^^^^^^^^^
           once    every step, forever
```

Two terms with opposite characters, so a fixed-N run mixes them into one number whose verdict depends entirely on which N was chosen. Each run therefore has two spans:

**Phase A** ends on the arm's own condition. On the Blaze arm that is the planner reaching `Settled` *and* its equivalence verdict being in — and the whole span is **timed in full**, because it **is** the fee. Selection's cost is discovery, sampling under suboptimal candidates and the switches themselves; a measurement that discarded any of it would be the flattering number rather than the true one. Waiting for the verdict rather than for `Settled` alone is deliberate: the gate's two probes are part of what the fee buys, and outside the fee they would appear as two anomalous steps inside the measurement window.

On a stock arm there is nothing to settle, so phase A is an untimed warm-up ending when step time stabilises.

**Phase B** is the measurement window — the same number of seconds for every arm, every step's duration recorded at full resolution. Full resolution rather than a summary because the forecast's uncertainty envelope *is* the measured wobble, and a mean cannot be un-averaged.

Phase A is capped at 4,000 steps or 240 seconds by default, whichever first, and — since 2026-08-25 (`45c2cdd`) — **both caps are env-overridable per run**: `BLAZE_TRAIN_MAX_FEE_STEPS` and `BLAZE_TRAIN_MAX_FEE_SECONDS`, read once via `phase_a_max_steps()` / `phase_a_max_seconds()` in `run_hand_rolled_training_loop.rs`, falling back to the compiled defaults when unset or unparsable. The defaults themselves did not move. A run that hits whichever cap is in force still sets `fee_is_lower_bound` in its summary, and that flag is the difference between a fee and a floor — raising the cap is a per-experiment decision the trace records, never a global loosening.

**The default was measured sitting exactly on the boundary it guards, which is why the override exists.** attention@256's ~100-candidate space settled at 3,552–3,612 steps across three repeats — inside the 4,000-step default by a whisker — while attention@257's larger space needed more and hit the cap mid-`Sampling` in all three repeats, producing "windows" whose bands read 173–179% because rotating candidates were being measured as if one plan were running. See *Rounds 2–4* below for what raising the cap then found.

**The stability rule is borrowed, not invented.** The last eight step intervals against the eight before them, within 10% — the same rule `blaze-burn`'s planner uses to leave its own warming state. If the two arms decided "warm" by different rules, the spans being compared would not be the same kind of span.

---

## Measured — 2026-08-24, Apple M5, burn 0.22.0-pre.2 @ 2c06be35

### The backward pass fuses, and it changes the plan space by an order of magnitude

The single most valuable thing this folder has produced. Merge boundaries the planner's own discovery window finds:

```
                forward-only     with a backward pass
  cnn                      0                       16
  mlp                      5                       51
  attention              5–8                       99
```

The CNN's row is the one that settles it. Forward-only, Burn accepts **zero** block merges on a convolutional graph — the merge axis is empty, and every negative result on it is "a search with nowhere to go" rather than a search that came back empty. With the backward pass in the graph there are sixteen. The project's oldest inferred ledger row is now measured, and the root `CLAUDE.md` owns the promoted row.

Two caveats travel with it: this establishes that the backward pass *fuses and offers merge decisions*, not that any of them is worth taking, and these are one run each rather than a repeated measurement.

### The planner keeps Burn's own plan on all three

```
  arch        settle step   fee        settled rate   final accuracy
  cnn             190–708   3.9–10.6 s    12.4 ms      95.3% @ 1507 steps
  attention           997   67.1 s        32.5 ms      —
  mlp                 547   76.6 s       108.1 ms      99.6% @ 627 steps
```

Every one of them decided *"kept the framework's plan — nothing beat it past the noise band"*, where forward-only the MLP wins by 19% and attention by 4.22%. **Neither forward-only win reproduces on a real training step.**

The mechanism is visible in the boundary counts above rather than mysterious. Greedy round 1 now races roughly a hundred single cuts instead of five, each of them moving a step that is about three times larger, so each candidate's effect on the *total* is a fraction of what it was — and the 3σ settle gate correctly refuses all of them. Whether that is dilution, a combination the greedy rounds cannot see, or a genuine absence of headroom on the full step is **open**, and it is recorded as the next real question rather than answered here.

**Superseded 2026-08-25 (round 3/4, `cc5d22f`): the gate now fires under autodiff, and on both remaining candidates.** This paragraph is kept as the record of the state through 2026-08-24 — see the new section below for what actually happened. As of round 3, attention@257 (raised fee caps) settles on an intermediate partition (`[0 1][2 3][rest]`) in all three repeats, verified bit-identical with the plans proven distinct. As of round 4, attention@258 — measured here as a forward no-fusion cell — settles on an intermediate beating both stock endpoints, also verified. Six of six forward no-fusion members are now either full-class or intermediate-class under training. **The sentence that followed here — "the no-fusion class comes up empty under autodiff on every candidate tried" — was true of every candidate tried up to round 4 and was FALSIFIED in round 7 by `lstm_char`.** See *The training-regime class map is complete* below; the defection half of the finding survives intact, the emptiness half does not.

The `cnn` fee spanning 3.9–10.6 s across two runs of the same configuration is not instability in the measurement — greedy rounds are seeded by whichever single cut wins its round, and where several are worth roughly nothing, round order is decided by noise. It is why the protocol takes three repeats.

---

## Measured — 2026-08-25, rounds 2-4: the cap was the confound, not the headroom

The "planner keeps Burn's own plan on all three" verdict above was taken with Phase A capped at its default. The 27-run protocol (`12311d9`) and the class screens exposed that attention@257's plan space needed longer than the cap allowed to settle, which is a different finding from "no headroom exists" — and rounds 3 and 4 (`cc5d22f`), run with the caps raised via `BLAZE_TRAIN_MAX_FEE_STEPS`/`BLAZE_TRAIN_MAX_FEE_SECONDS`, confirm the distinction.

**Round 3 — attention@257, raised fee caps.** Settles on the same intermediate partition, `[0 1][2 3][rest]`, in all three repeats, verified bit-identical with the plans proven distinct beforehand. Settled rate 33.35 ms/step against stock-none 35.07 ms/step and stock-full 36.32 ms/step. The cap-4 confirmation block run alongside it was thermally contaminated mid-run — rates jumped ~15% for both the reference and the capped arm — and is recorded as inconclusive rather than as a result; round 2's three non-overlapping ops-per-kernel pairs remain the cleaner cap-axis evidence, now secondary in importance to this merge-axis result.

**Round 4 — attention@258, a forward no-fusion cell.** Under training, full fusion beats no fusion outright (26.57 ms/step against 27.31 ms/step) — the opposite ranking from the forward-only classification, which called 258 a no-fusion shape. The planner then finds an intermediate beating both stock endpoints: 26.04 ms/step, settled at step 7077, verified. mlp@1026 defects to full fusion like its width siblings (1024, 1032) and the planner correctly keeps the framework's plan there — the one candidate in this round where the planner's answer was "nothing beats Burn's pick", and it was right.

**The headline this batch establishes: six of six forward no-fusion members are now either full-class or intermediate-class under training.** Every architecture that looked like a clean no-fusion win on the forward-only instrument — attention@257, attention@258, mlp@2049, mlp@1025/1026's siblings — has, once measured with a backward pass and (where needed) a long enough fee window to let the planner finish exploring, landed on full fusion or an interior optimum instead. No forward-only no-fusion verdict has survived contact with autodiff.

**That headline is half of the finding, and rounds 5-7 supplied the other half.** Read alone it invites the conclusion that a backward pass abolishes the no-fusion class, and `lstm_char` disproves that directly. The complete two-part statement is below in *The training-regime class map is complete*; it is worth stating in both places because the defection result and the emptiness result look like one claim and are not.

**The equivalence gate is no longer unexercised.** The 2026-08-24 state — *"a planner that keeps the reference plan has nothing to verify… the gate is exercised on the forward-only path only"* — is superseded. Both attention@257 (round 3) and attention@258 (round 4) settled on non-reference plans and both were verified bit-identical to the reference output, closing the gap named in *Gaps and planned work* item 3 below. `probe()` has now executed for real inside a measured protocol run, not only inside the 2026-08-24 smoke-mode double-call.

**Raw evidence.** 27 protocol runs, the class screens (`mlp@2049`, `attn@257`, `attn@384` as stock pairs), both ops-per-kernel cap sweeps, and round 2 are committed under `results/night-block-2026-08-25/` in `12311d9`; rounds 3 and 4's traces and logs are in the same directory, committed in `cc5d22f`. Every trace carries its header (architecture, dataset, shape, seed, Burn revision, run shape) and its summary (fee, settle step, window statistics, first/last-100 drift fields, equivalence verdict where exercised).

---

## Measured — 2026-08-25, rounds 5-7: the training-regime class map is complete

**One architecture per class now exists in the training regime, which is the contingency rule the owner set, satisfied on the last candidate of the last round.** Rounds 5, 6 and 7 (`8826258`, `290c968`, `996b422`) took the hunt through five more shape variants, three architectures this repository had never trained, and four production models with real trainer features.

```
class            member(s)                                      how it was settled
────────────────────────────────────────────────────────────────────────────────────
intermediate     attention@257, attention@258, MOE              planner found it live
  ── strongest:  moe, 13.2% past the best setting a stock user can choose
no fusion        LSTM_CHAR                                      stock screens, 22% apart
  ── the class's only witness under a backward pass
full             mlp family (all widths tried) · attention@260  screens, one-sided
                 /384/516 · cnn · contrastive · gpt_mini
                 endpoints
unresolved tie   gemm · resnet_mini                             inside their own bands
```

### The two-part finding, because half of it was the standing claim and is now wrong

The earlier sections of this file say the no-fusion class "comes up empty under autodiff". That was an honest reading of every candidate tried through round 4, and round 7 falsified it. The finding that replaces it has two halves that must travel together:

1. **Every forward-only no-fusion winner defects under training.** Six of six — `mlp@1025`, `mlp@1026`, `mlp@2049`, `attention@257`, `attention@258`, `attention@384` — land full-class or intermediate-class once a backward pass is in the graph. This half is unchanged and still holds.
2. **Training produces its own no-fusion winner, on a family the forward screens never flagged.** `lstm_char` — Burn's own `Lstm`, two layers, dropout between them, AdamW — measures no fusion **22% faster** than full fusion on the stock screens alone (274.75 / 273.34 against 352.86 / 351.83 ms/step, far outside 2.7-8.7% bands).

So the class is not empty; it *moved*. The regime change does not abolish no-fusion, it relocates it from wide feed-forward graphs at unaligned widths to a recurrent one — and no forward-only screen would have found it, because nothing in the forward repertoire resembles a timestep loop.

**A count that is easy to get wrong, stated exactly.** Round 5's five shapes — `mlp@513`, `mlp@1537`, `mlp@3073`, `attention@260`, `attention@516` — have **no forward-only counterpart at all**. They screened full-class under training, which *extends* the full class; it does not add to the defection count, because there was no forward-only no-fusion verdict for them to defect from. The defection count is six, and it is six of the six shapes named in point 1.

### lstm_char, the witness, found live and verified

The screens settle the class on stock Burn alone. The planner then found the same answer the expensive way, twice:

```
repeat  settle   boundaries   window            equivalence
──────────────────────────────────────────────────────────────────────────────
r1       2057       134       NOT QUOTABLE      VERIFIED within rounding, 9.51e-10 rel
                              (thermal          — plans observed to execute differently
                              staircase)
r2       2047       134       283.43 ms         VERIFIED within rounding, 1.16e-10 rel
  (7b, post-cooldown)         at 2.12% band     — plans observed to execute differently
```

**134 boundaries is the largest plan space anything in this project has offered**, which is worth holding against the no-fusion hypothesis rather than assuming the two agree: "many merge decisions available" and "fusion pays here" are different claims, and here the largest space resolves to taking none of them.

The `within rounding` verdicts rather than `bit-identical` are expected and are not a weaker result: running unfused changes accumulation order, and 9.51e-10 relative is that signature. The r1 window is a cooling curve and is not quotable — `results/CLAUDE.md` owns the staircase signature and the asymmetry behind it.

**The mechanism is recorded as a hypothesis and nothing here tests it.** A recurrent stack is 128 sequential timesteps of small kernels whose fused forms carry state dependencies fusion cannot amortise, so welding buys register pressure rather than saved traffic. The measurement does not need the mechanism to stand.

### moe is the strongest intermediate result the project holds

Both round-7 repeats chose the same intermediate `[0][1][rest]` and settled at **the same step, 7957, twice** — reproducibility this protocol exists to buy — verified bit-identical with the plans proven distinct, windows 122.63 / 123.19 ms at 2.24% / 2.08% bands with `fee_is_lower_bound` false.

**Quote 13.2%, not 11.6%.** Both figures are in the commit record and they differ by their denominator: `290c968` compared against a single best screen (139.0 ms), while `996b422` and `results/takeover-claims.md` use the median of both `stock_full` repeats (141.52 ms), which is the method the claims file states and the method its sibling arms use. 13.2% past the best setting a stock user can choose, 50.7% past the worst. The round-6 capped run's mixed window (124.4 ms) under-sold the settled rate by about 1% and is superseded.

The result that will carry the write-up: **Blaze is ahead of the best stock setting before it finishes selecting.** The fee period's mixed rate already beats stock full's settled rate, so at the moment of settling stock full has spent 1126 s against Blaze's 1035 — a 91 s lead with the entire fee charged, and no crossover to wait for.

### The two honest nulls, and one prediction this file made that came true

**`gpt_mini`'s equivalence verdict is INCONCLUSIVE, and this file predicted the mechanism before it fired.** The planner chose an intermediate (`[first 21 ops][rest]`, settle 6727, fee 732 s) whose within-run advantage over the framework plan in the same thermal state is about 1% — 94.09 against 95.10, real but modest. Both probes dispatched identically, so the plans were never observed to differ and the agreement establishes nothing. The narrower-equivalence-claim section below already said why: on a non-autodiff device, dropout takes a different code path, so the probe verifies the **inference** graph, and train-only structure means a plan chosen on the training graph need not alter the inference graph's dispatch. That was written as a stated cost and is now a measured outcome.

Its cross-run rate comparison is a trap rather than a result: 94 ms against the screens' 82 is thermal apples-to-oranges, and the run's own pre-selection framework-plan rate read 95.1 — the level shift, not the plan.

**`autoencoder` is a weak cell rather than a classified one.** It leans full (2.84 against 3.66 ms) but its 32-35% bands on a 2.8 ms step are measurement granularity. Its hypothesis — that a graph whose gradient begins at a plain elementwise difference rather than a softmax Jacobian might behave differently — is **not answered**, because the instrument cannot resolve anything at that step size. Re-running it at a larger batch is the way to actually ask the question.

`resnet_mini` is a near-tie (184.5 against 187.1, 1.5% apart at 1.1-2.2% bands) — the cnn pattern on a real conv net with batch norm and momentum. `gemm` is the round's quiet finding and is kept as an argument rather than discarded as a null: on a workload where the setting genuinely does not matter, the whole cost of not knowing is one bounded fee, while stock's A/B run to learn the same fact costs more than Blaze's discovery that the answer is "either".

**Raw evidence** for all three rounds is under `results/night-block-2026-08-25/` as `r5-*`, `r6-*` and `r7-*`; `results/CLAUDE.md` reads the block off trace by trace and owns the quotability rules.

---

## The two forced-plan controls both reach the training path, verified structurally


Added 2026-08-24 under the owner's contingency rule: when a workload lands outside its predicted class under training, it is re-screened and the hunt continues until one-per-class holds **in the training regime**. **That rule was satisfied on 2026-08-25 by `lstm_char` in round 7** — see the class map above — so the controls below are no longer load-bearing for the hunt itself. They remain the separator between "the planner is blind" and "the headroom is genuinely absent", which is a question the completed class map does not answer. Screening needs the shape axes and needs a way to ask whether the planner is blind or the headroom is genuinely absent.

**Both controls were verified functionally rather than by timing**, because the observable is structural and a structural observable does not need a quiet machine. `recorded_execution_counts()` returns fused kernels executed and operations that ran unfused, over a whole run. A control that binds moves those counts; one that never reached the path cannot.

`BLAZE_MAX_OPS_PER_KERNEL` is read inside the patch's fuser, so it should bind in any binary built against `burn-blaze`. It does, on all three, with the planner off and four training steps:

```
              uncapped              cap 2            fused    unfused
  cnn         48 / 167       ->     51 / 455         +6%      +172%
  mlp        328 / 1394      ->    779 / 3841       +138%     +176%
  attention  190 / 1272      ->    206 / 3019        +8%      +137%
```

The unfused column is the one that carries the proof. Closing a fuser after two operations pushes everything past the cap out of the fused block, so the same work arrives as far more unfused operations — 2.4× to 2.8× more — while the fused-kernel count moves much less, since the blocks are more numerous but each far smaller. That shape is what a binding cap looks like, and it is visible on the *training* path, backward pass included.

Both forced controls bind too, on attention with the planner off:

```
  reference (no control)            190 fused / 1272 unfused
  --veto-mask 0x3f                  184 / 1401     positions 0-5
  --veto-mask 0xffffffffffffffff    520 / 1826     positions 0-63 ONLY
  --veto-boundaries 99,103,104,197  201 / 1278     positions no mask can reach
```

The third row is worth reading carefully because it looks backwards twice over, and one of the two readings was wrong in this file's first version.

It looks backwards first because vetoing merges *increases* the fused-kernel count. That part is correct and is the distinction the patch was extended to capture: refusing a merge still leaves each block internally fused, so the work arrives as many small fused blocks rather than a few merged ones. "Refuse every merge" and "do not fuse at all" both accept zero merges while executing completely differently, and conflating them once cost this project a 19% win it had already measured.

**It was also labelled "every position vetoed", and that is false.** `should_veto_merge` tests `boundary < 64` before consulting the bitmask at all. A `u64` of all ones vetoes positions 0–63 and nothing above, and its effect on the higher boundaries is by *cascade* — blocking the low positions stops the graph ever reaching the states where the higher merges are proposed. Corrected on 2026-08-25 after an adversarial review measured the graph it was claimed over.

### The mask's 64-position ceiling is the reason `--veto-boundaries` exists

Measured on attention under a backward pass: **42 of 99 discovered boundaries are below the ceiling; 57 are not.** Boundaries run out to position 197. So a mask sweep that finds nothing is *indistinguishable* from a winning cut sitting out of range — which is exactly the question a headroom separator is for, and would have been answered wrongly with confidence.

The project had already learned this and already built the fix. The patch's `VETO_BOUNDARIES` control takes a list with no ceiling, and its own doc comment — written when the stride veto failed — says the mask reaches only 0–63 and that a sweep over it *"would look thorough and explore a few percent of the space."* The first version of this work shipped the retired instrument as the CLI separator and left the unlimited one env-only. `--veto-boundaries` now reaches it.

**Prefer `--veto-boundaries`.** The mask is kept because a `u64` is a convenient sweep shape for a small low-numbered partition, and because deleting a working control to prevent a misreading is the wrong trade — but the binary prints the ceiling as a warning whenever `--veto-mask` is passed, and every structural run carries `merge_boundaries_maskable` in its trace.

### The caveat that must travel with every forced plan

**Cut positions are stream positions, and under a backward pass they do not map onto the forward-only ones.** The same graph discovers an order of magnitude more of them — attention goes from 5–8 to 99 — so position *n* taken from a forward-only run does not select the decision it selected there. A forced plan under autodiff is an **exploration tool, never a replay of a forward-only winner**, and any result from one is about the plan that ran rather than about the plan someone meant to reproduce.

The caveat is printed by the binary whenever a forced control is passed, not only written here, because this is exactly the number someone will quote.

### What the trace reports, and why it reports it twice

A forced control can be completely inert while the trace says it was applied — measured, `--veto-mask 0x30` on the MLP produces `328/1394`, byte-for-byte the unmasked reference. "A different plan is frequently the same plan" is this project's most expensive recurring trap, and a summary echoing the *request* back is the same failure `shape_fields` exists to prevent on the shape side.

So a structural run's summary carries `forced_veto_mask_requested` **and** `veto_mask_in_force` **and** `veto_boundaries_in_force`, plus `merge_boundaries` — the boundaries Burn actually accepted — and `merge_boundaries_maskable`. The requested/in-force split is not pedantry: the patch reads `BLAZE_VETO_MASK` and `BLAZE_VETO_BOUNDARIES` from the environment itself, so a run with no flag at all can be masked, and the first version of the adaptive guard checked only the CLI argument and let exactly that through.

### The structural recording is armed only for runs that want it

It was armed on every planner-off run, on the reasoning that counting is not timing. Two independent reviews landed on it and the second found what that reasoning missed: the generation bump takes the process off the patch's own documented fast path — `find` short-circuits at generation zero, commented *"This keeps stock behaviour genuinely untouched"* — so every plan lookup filters and collects instead, allocating per lookup, and the recording adds a lock acquisition and an atomic per dispatch on top.

The patch is priced at |overhead| ≤ 0.14% and that figure was taken with neither active; the stock arm is pristine Burn and pays nothing by construction. Arming this on an ordinary `--window-seconds` run would have put an unpriced instrument on the treatment arm alone — which does not present as an error, it presents as patch overhead.

Armed now only for a smoke run, a forced-plan run, or a run with the ops cap set. All three are runs whose durations nobody intends to quote, and all three are runs where "did the control bind?" is the point. A plain timing run carries no `fused_kernels` field at all, which is how to check it.

### Three things are refused rather than ignored

Each would otherwise produce a run whose trace describes something that did not happen, which is worse than a run that did not happen.

```
  --width on cnn or attention        exit 2 — that architecture has no hidden
  --dim on cnn or mlp                        width / model dimension, and
                                             silently ignoring it makes the
                                             trace disagree with the command line
  --veto-mask with adaptive on       exit 2 — two writers to one global mask,
                                             and the planner wins every race
  --veto-mask on blaze-baseline      exit 2 — pristine Burn has no plan control;
                                             that absence is what makes it a
                                             baseline rather than a treatment
```

---

## The no-fusion hunt's three, smoked 2026-08-25

9 of 9 configurations, 20 steps each, ~43 s total, on a machine that had just finished a measurement round. **Indicative only** — nothing is warmed, the Blaze arm is still `Sampling` at step 20, and no timed window was run.

The per-step column is **one sample, not a median.** At 20 steps the loop writes a step record every tenth step outside a measurement window, so each run logged exactly two — indices 0 and 10 — and there is nothing to take a median of. The nine values below are the step-10 record verbatim. The traces' own `window_median_ms` field sits at `0.000000` in all nine files, because no measurement window ran.

```
                 step 0     step 10 (n=1)      loss over 10 steps
  contrastive
    stock_full   5828.6 ms        52.31 ms     2.3158 -> 1.5421
    stock_none   1211.3           56.18        identical
    blaze         1560.3          52.41        identical
  gemm
    stock_full   4276.2            5.98        2.3069 -> 2.0985
    stock_none   1270.5            6.25        identical
    blaze         864.5            6.22        identical
  moe
    stock_full   3934.5          125.46        2.3932 -> 0.5150
    stock_none   2345.8          222.85        identical
    blaze        1854.4          124.98        identical
```

Loss falls on all three and is identical across all three arms, which is the standing check that the shared-by-source arrangement is running one program twice. The probe is deterministic on all nine, over 10,240 values on the two batch-1024 graphs and 2,560 on the mixture.

**The mixture wants fusion badly under training.** Its no-fusion arm is 78% slower than full fusion — 222.85 against 125.46 ms — which is the largest fusion-worth gap any training workload here has shown. That ratio is one step-10 sample over another and inherits the n=1 caveat above; it is a lead, not a measurement. That is a fact about `stock_none`, not a verdict on the planner, and it says the interesting question on this graph is whether an *interior* partition beats full fusion rather than whether no-fusion does. **That question was asked and answered in rounds 6 and 7: it does, by 13.2%, and it is the strongest intermediate result the project holds** — see the class map above.

**Boundary counts under autodiff, and the one that has a forward number to compare against:**

```
  contrastive    88     forward count not recorded
  gemm           33     forward count not recorded
  moe            75     forward {2, 4, 9} = 3, invariant across E=2/4/8
```

The mixture's 3 → 75 is a **25× expansion**, the largest ratio measured so far and well past attention's 5–8 → 99 and the MLP's 5 → 51. If the planner finds an intermediate here it is a third witness for the interior-optimum claim; if it does not, the honest reading is that the forward cut set did not survive into the training graph rather than that the effect was never real.

**Only one of moe's three forward cuts is attributed, and this file said all three were.** Corrected 2026-08-25 after a review caught it. `crates/blaze-bench/CLAUDE.md` is the primary record and it is narrower: **b2 is the only cut id in this repository attributed to an operation**, because it is the only one whose dominance was counted and found overwhelming. b4 is not an `Add` seam — it is `NumericFloat::Sub` inside the gate softmax and `NumericFloat::Mul` in the expert-join segments, so reading it as one graph location is wrong. b9 is uncharacterised.

That correction landed in `416479e` on 2026-08-24, from an independent review of *exactly this over-reach class*, and this file reintroduced the wide claim in new prose a day later while citing no new counting. It is worth naming as a recurrence rather than a typo: a killed claim came back wearing different words, which is the failure mode a diff-level check cannot see.

`gemm`'s 33 is worth flagging for the opposite reason: this is the graph chosen for having the *least* for fusers to weld, and it still discovers 33 merge decisions once a backward pass is in it. Whatever "matmul-dominated" means forward-only, it does not mean a small plan space under training.

---

## The production round — real architectures with real trainer features

Added 2026-08-25 on the owner's direction: **the architectures so far are not how real networks are trained.** Everything above this section is a fusion topology wearing a loss — a body lifted from `networks/` with an embedding and a head bolted on, a constant learning rate, no regularisation and no schedule. These four are real architectures trained the way real networks are trained, kept deliberately light at MNIST and tiny-Shakespeare scale.

| | shape | what makes it real | hypothesis, recorded before measuring |
|---|---|---|---|
| `gpt_mini` | 4 blocks, dim 256, seq 256, batch 8, 8 heads | pre-norm `LN → MHA → res → LN → MLP(4×) → res`, token+positional embeddings, dropout 0.1, label smoothing 0.1, AdamW with weight decay, **cosine LR with warmup** | the intermediate lives here — its bare-attention core carried one at dims 257/258 |
| `resnet_mini` | 9 convolutions, stem 32, stages 32-64-128, batch 64 | conv-bn-relu with skip connections, 1×1 projections only where the shape changes, global average pooling, label smoothing, **SGD with momentum on a step-decayed rate** | full-fusion class; Blaze ties at a small fee |
| `lstm_char` | 2 layers, hidden 256, seq 128, batch 16 | Burn's real `Lstm`, dropout between layers, AdamW | **CONFIRMED 2026-08-25 — the no-fusion winner, 22% past full on the screens, planner-found and verified twice** |
| `autoencoder` | 784-512-128-32-128-512-784, batch 256 | MSE reconstruction, AdamW | genuinely open — see below |

**`lstm_char` is the one to watch, and the reason is structural rather than hopeful.** Every other workload in this tree is a wide feed-forward graph whose operations are available to the fuser all at once. A recurrence is the opposite: the timestep loop is a long dependency chain of small kernels, each waiting on the last, so there is little parallel surface to weld and a fuser that bundles aggressively may simply be lengthening the critical path. Nothing else in the repertoire resembles it — it is a new execution shape rather than a variant of an existing one.

**The hypothesis held, and it is the only one in this table that did.** Round 7 measured no fusion 22% ahead of full fusion on the stock screens, and the planner independently settled on no fusion across 134 discovered boundaries in both repeats. The structural reasoning above is therefore the *predicted* mechanism rather than a post-hoc story — worth noting because this project has more falsified predictions than confirmed ones, and a prediction registered before the measurement is the stronger evidence.

**`autoencoder` is the only workload whose gradient does not begin at a softmax.** Every graph this project has measured, in either regime, ends in a softmax cross-entropy, so the backward graph has had exactly one shape throughout. This one has no classifier head and no softmax anywhere: its target *is* its input, and the gradient entering the network is a plain elementwise difference rather than a softmax Jacobian. What that does to the backward pass's fusion decisions is not something any existing result predicts, which is why its hypothesis is "open" rather than a guess dressed as one.

**It is still open after round 7, and for a reason that is about the instrument rather than the graph.** The workload ran, and it leans full fusion (2.84 against 3.66 ms/step) — but its window bands came back at **32-35% on a 2.8 ms step**, which is measurement granularity rather than workload variance. Nothing can be read off it, so the softmax-free backward graph remains unmeasured. Asking the question properly needs a larger batch to lift the step off the timer's floor; the workload itself is not at fault.

### Smoked 2026-08-25 — 12 of 12, and all four train

Twenty steps per configuration, ~2m17s total, on a quiet machine immediately after round 6.

```
                     step 0      step 10      loss over 10 steps
  gpt_mini     full  8912.0 ms    82.32 ms    4.3445 -> 4.2378
               none  1899.7       104.12      4.3445 -> 4.2378
               blaze 1897.6        81.59      4.3445 -> 4.2378
  resnet_mini  full  6991.8       200.41      2.3428 -> 2.2065
               none  1440.6       186.66      2.3428 -> 2.2066
               blaze 1340.3       184.56      2.3428 -> 2.2065
  lstm_char    full 12481.0       362.78      4.1875 -> 3.2710
               none  1103.3       272.14      4.1875 -> 3.2710
               blaze 2385.6       351.35      4.1875 -> 3.2710
  autoencoder  full  8833.1         6.55      1.0275 -> 1.0092   (MSE)
               none  1530.9         3.31      1.0275 -> 1.0092
               blaze 1707.2         6.12      1.0275 -> 1.0092
```

Indicative only — nothing warmed, no window run, and the Blaze arm is still `Sampling` at step 20 on three of the four. The probe is deterministic on all twelve, which is the load-bearing confirmation of the device-gating argument above: `gpt_mini` carries dropout and `resnet_mini` carries batch normalisation, and both probe identically twice.

Boundary counts under autodiff: `lstm_char` **134**, `gpt_mini` **94**, `resnet_mini` **49**. The recurrent model has the largest plan space in the entire repertoire, which is worth holding against its no-fusion hypothesis rather than assuming the two agree — "many merge decisions available" and "fusion pays here" are different claims. `autoencoder` reports none: at 6 ms a step it had not left `Warming` by step 20, and discovery's window runs to the end of warming.

### The cross-arm check passes, and its one interesting divergence is batch norm

```
  arch          stock_full vs blaze_adaptive    stock_none vs stock_full
  gpt_mini      EXACT, every digit              2.360e-07
  resnet_mini   EXACT, every digit              6.390e-05
  lstm_char     EXACT, every digit              0
  autoencoder   EXACT, every digit              0
```

**The left column is the check.** `stock_full` and `blaze_adaptive` are different binaries compiled against different Burn checkouts, and they agree to every recorded digit on all four workloads. That is the drift detector reporting no drift.

The right column is the arm deliberately running a different fusion plan, and it differs at f32 accumulation-order magnitude — identical where the plan is identical, epsilon apart where it is not, which is the pattern already on record for the CNN.

**`resnet_mini`'s 6.4e-5 is 270× the transformer's and is not a defect.** Two mechanisms compound it, and both are batch norm. Its variance is a sum of squares, which is the most accumulation-order-sensitive reduction anywhere in this tree; and its running statistics carry each step's difference forward into the next, through nine normalisation layers. So a machine-epsilon difference at step 0 is amplified rather than damped by step 10. Anyone reading a larger number here later should check whether the two same-plan arms still agree exactly before suspecting drift — that is the discriminator, not the size of the gap.

### Comparability, stated exactly, because `gpt_mini` will be read as an attention result

`gpt_mini` is a **superset** of the measured attention cell, not a re-measurement of it. Its core sits at the v1 gate's dimensions — dim 256, seq 256, batch 8, 4 blocks — and a full block adds two LayerNorms, a 4× MLP sub-layer, a causal mask fill and dropout nodes on top of that core. Read a result here as being about a transformer block whose core is the measured cell. `resnet_mini` has no forward-only counterpart at all: the bench's plain CNN discovers **zero** merge boundaries, so there is no verdict to compare against and the interesting number is its training-graph boundary count.

### Determinism, which three of these four threaten and the device settles

The probe must be a deterministic function of fixed state. Dropout, batch normalisation's running statistics, and a stochastic activation would all break that — and the mechanism that saves it is the same in every case, **read out of the vendored source rather than assumed**: stochastic and stateful layers in this Burn revision branch on `input.device().is_autodiff()`.

```
  Dropout        returns its input unchanged on a non-autodiff device
  RRelu          fixed midpoint slope, identical to LeakyReLU
  GaussianNoise  returns its input unchanged
  BatchNorm      NOT stochastic, but STATEFUL — on an autodiff device it
                 computes batch statistics and updates its running buffers,
                 so two consecutive calls give two different answers
```

Those four are the complete inventory of `is_autodiff` branches in `burn-nn`. The probe runs `model.valid()` against inputs built on the **plain** device, so all four take their inference branch and the probe is deterministic for free. That is why dropout is left at a real 0.1 rather than zeroed: zeroing it would remove a trainer feature this round exists to exercise, and it buys nothing the device gating does not already give.

**The cost is a narrower equivalence claim, and it is stated rather than hidden.** On a non-autodiff device these layers take a *different code path*, so the probe verifies the **inference** graph rather than the training graph. On `gpt_mini` and `resnet_mini` the gate therefore says the chosen plan computes the framework's answers on the inference graph. Nothing verifies the training graph's arithmetic, and no probe built on `valid()` can.

**This stopped being a stated cost and became a measured one in round 7.** `gpt_mini`'s planner chose an intermediate and the gate returned **INCONCLUSIVE**: bit-identical, but both probes dispatched identically, so the two plans were never observed to differ. That is precisely the failure this paragraph predicted — stream positions chosen on the training graph need not alter the inference graph the probe runs, and dropout is the structure that decouples them. An INCONCLUSIVE verdict is not a pass and is recorded as its own outcome; `results/CLAUDE.md` owns the three-way reading of the field.

### Three framework traps this round walked into, all found by reading the source first

- **`generate_autoregressive_mask` returns `true` for MASKED OUT.** The opposite convention would train the model to predict the token it was just given; the loss would collapse toward zero and every pass line would still read green. Confirmed twice in the vendored source — the helper's own test expects the upper triangle `true`, and `mha.rs` consumes it as `mask_fill(mask, min_float)`.
- **`MseLoss` panics at runtime on `Reduction::BatchMean`.** It supports `Mean`, `Auto` and `Sum`, and its match arm is `other => panic!`. The autoencoder uses `Reduction::Mean`.
- **The two optimiser configs do not share a shape.** `AdamWConfig::with_weight_decay` takes a bare `f32` and defaults **on** at 1e-4; `SgdConfig::with_momentum` takes an `Option<MomentumConfig>` and must be wrapped in `Some`. Their gradient-clipping fields are even spelled differently — `grad_clipping` against `gradient_clipping`.

### Why the learning-rate schedule is hand-rolled when Burn ships one

Burn has `SequentialLrSchedulerConfig`, and cosine-with-warmup is literally its own doc example — two schedulers, one milestone. It was not used, and the reason is a property this rig needs that the framework's does not provide.

`LrScheduler::step(&mut self) -> LearningRate` is **stateful**: it advances an internal counter and takes no step index. `schedule_learning_rate::rate_at(step)` is a **pure function of the step index**. The three arms are separate processes taking different numbers of steps in the same measurement window, and a stateful scheduler that desynchronised — one missed call on a branch, one double call — would have them applying different rates at the same index, computing different gradients, and diverging in loss. That divergence is the exact signal this rig uses to detect that the two binaries have drifted apart, so a schedule that could produce it would be destroying the instrument that detects it, and the symptom would read as a fusion bug.

The pure version is also testable without a GPU, and it avoids `init()` returning a `Result` that panics on a learning rate above 1.0. Burn's remains the right choice for an ordinary training job; it is the wrong one here.

---

## What pinning the forward shape does and does not buy

Worth stating before a write-up leans on "the same cell" as though it settled something.

The three no-fusion-hunt shapes are frozen at their measured cells, and the justification is comparability with the forward-only verdicts. That justification is **weaker than it reads**, and this folder's own boundary table is what weakens it: moe's forward graph exposes 3 merge decisions and its training graph exposes 75. So roughly **96% of the decision space being measured under training has no forward-only counterpart at all**, and pinning the forward shape guarantees fidelity of the minority component.

Pinning is still strictly better than not pinning — it costs nothing, it removes one free variable, and without it a disagreement could not even be attributed. But "it is the same cell" is a statement about the graph's *shape*, not about the decision space the planner actually searches, and the two have been measured to differ by more than an order of magnitude. Do not let the phrase carry more weight than that.

---

## Traps

- **A feature on one crate's `burn` and not the other's does not present as a compile error.** It presents as a patch-overhead figure. `crates/blaze-bench/Cargo.toml` and `crates/blaze-baseline/Cargo.toml` must carry identical `burn` feature lists, and both now carry `"dataset"` and `"vision"` for MNIST.
- **Do not add `autodiff` or `optim` to either manifest.** They are already on: burn's own `default` carries `optim`, and `optim = ["burn-optim", "autodiff"]` (`vendor/burn-stock/crates/burn/Cargo.toml:25-33,92`). Naming them restates what is on and invites someone to "fix" it later by setting `default-features = false`, which would remove them.
- **`device.autodiff()` panics if called twice.** Autodiff is a property of the device in this Burn revision, not a type parameter. `build_trainable_workloads::build` derives it exactly once, from the plain device the caller already holds, so no call site can double it.
- **MNIST's loader panics rather than erroring, and its cache has no checksum.** `MnistDataset::train()` returns `Self` with no error channel, and its cache gate is existence-only — so an interrupted first download leaves a truncated file that passes forever and panics inside the header read on every later run. Recovery is deleting `~/Library/Caches/burn-dataset/mnist/` by hand. `scripts/run-real-workloads.sh` verifies the four byte counts before any binary runs; this folder does not and cannot.
- **The probe must stay deterministic.** `verify_settled_choice` calls it twice and attributes any difference to the fusion plan, so a stochastic forward path would make it accuse the planner of changing an answer it never touched. **That used to be guaranteed by "there is no dropout anywhere in `define_real_training_models.rs` and there must not be", and the production round made that false** — three of its four models carry dropout and one carries batch normalisation. What guarantees it now is that every stochastic or stateful layer in this Burn revision is device-gated and the probe runs on the plain device; what a model must not add is randomness or state that is *not* device-gated, such as a hand-rolled sampling step or a counter mutated in `forward`. The probe also draws its fixed batch from a **separate** sampler stream, so whether verification fires cannot change which examples training sees.
- **`PROBE_STREAM_SALT` must not equal `DeterministicSampler`'s internal salt.** That constructor XORs the seed with `0x9E37_79B9_7F4A_7C15`; salting with the same value cancels it and hands the probe the exact training stream — the failure the constant exists to prevent, wearing its own mechanism. Caught while writing it, and worth stating because the resulting bug is invisible.
- **Drift slices overlap below 200 window steps.** `first_100_mean_ms` and `last_100_mean_ms` share samples when the window is short, and on an 80-step window they came out byte-identical, which reads as perfect stability and means nothing. The summary carries `drift_slices_overlap` for exactly this; do not quote the drift check without it.
- **Nothing in code links these bodies to the graphs they transcribe.** `training/` references `networks/` only in comments; there is no shared type, no import, and no test comparing the pairs. Fidelity rests entirely on someone having read both. So **any future edit to `networks/{contrastive_head,gemm_epilogue,moe_gate}/` or `networks/mlp/` silently invalidates the comparison these workloads exist to support** — and the failure is the silent kind: the workload runs, the loss falls, the trace looks perfect, and the number is about a different graph. If you edit a `networks/` body, check whether `training/` transcribes it.
- **The source graphs validate their shapes and the transcriptions do not.** `ContrastiveHeadShape::validate()` and `MoeGateShape::validate()` implement a documented "fail loudly, never clamp" policy; the trainable constructors have no equivalent. Today nothing reaches them with a bad shape — every dimension is a constant and `--experts 0` is refused by the parser — so this is a missing guard rather than a live defect. `MnistMoeClassifier::forward` still carries `.expect("every block has at least one expert")`, whose guarantee in the source came from `validate()` and here comes from the parser instead.
- **Smoke figures are indicative and must never be quoted as measurements.** The first steps of any run pay kernel compilation and autotune — step 0 on the MLP was 8.6 seconds against a settled 108 ms — and in smoke mode no arm is warmed and none has settled.
- **The readback perturbs the step it happens on.** Loss and accuracy cost a device round trip inside the timed region, so the cadence is every 10 steps outside the window and every 200 inside it, and every step line carries `readback` so the paying steps are excludable rather than invisible.
- **A capped fee that has not actually finished settling looks like a working measurement.** Hitting `PHASE_A_MAX_STEPS`/`PHASE_A_MAX_SECONDS` mid-`Sampling` does not fail the run — it opens the measurement window on whichever candidate happened to be rotating in, then keeps rotating candidates through it. attention@257 at the default caps produced "windows" whose bands read 173–179%, which look like ordinary contention noise rather than what they are: several different plans being measured as if they were one. `fee_is_lower_bound` is the tell — check it before trusting a band that wide, and reach for `BLAZE_TRAIN_MAX_FEE_STEPS`/`BLAZE_TRAIN_MAX_FEE_SECONDS` rather than assuming the workload is simply noisy.

---

## Operating manual

Both binaries take the same flags. No `--train`, no training mode, and every existing environment-driven branch is untouched.

```bash
# the driver owns the datasets, the burn.toml rewriting and the protocol
scripts/run-real-workloads.sh --fetch-only
scripts/run-real-workloads.sh --smoke                    # 9 configurations
scripts/run-real-workloads.sh --full --window-seconds 60 # the 27-run protocol

# one run by hand — burn.toml decides which arm the stock binary is
./target/release/blaze-bench --train attention --arm blaze_adaptive \
    --window-seconds 60 --trace /tmp/attn.jsonl
crates/blaze-baseline/target/release/blaze-baseline --train mlp \
    --arm stock_full --smoke --steps 30

# the class screen: the same training workload at a different shape. The
# defaults are the measured cells and are never moved by these flags.
./target/release/blaze-bench --train mlp --width 2049 --smoke --steps 30
./target/release/blaze-bench --train attention --dim 384 --smoke --steps 30

# planner-blind or headroom-absent? force a plan with the planner off.
BLAZE_MAX_OPS_PER_KERNEL=2 ./target/release/blaze-bench --train mlp --smoke --steps 4
./target/release/blaze-bench --train attention --veto-mask 0x3f --smoke --steps 4

cargo test -p blaze-bench --release    # 36 tests, none needing a GPU
```

The trace is JSON Lines with four line kinds — `header`, `event`, `step`, `summary`. A reader that does not recognise a `kind` should skip the line rather than fail; the set is expected to grow. `step` lines appear once per step inside the measurement window and once per tenth step outside it.

---

## Gaps and planned work

1. **✓ Run the 27-run protocol.** RUN 2026-08-25, `12311d9` — 3 architectures × 3 arms × 3 repeats, 60-second windows, arm order alternated between repeats, committed as full-resolution JSON Lines traces plus orchestrator logs under `results/night-block-2026-08-25/`. No longer outstanding.
2. **✓ Answer why the forward-only wins do not reproduce, and run the class screen.** ANSWERED 2026-08-25, and the answer was narrower than any of the three hypotheses on the table: the no-fusion verdict simply does not survive contact with a backward pass, on any candidate tried. The class screen (`mlp@2049`, `attn@257`, `attn@384` as stock pairs) ran in the 27-run protocol and rounds 2–4; `mlp@1026` was added as a width sibling in round 4. See *Measured — 2026-08-25, rounds 2–4* above for the per-candidate results — full fusion or an interior optimum won every one of the six forward no-fusion members measured under training. The forced-plan separator (`--veto-mask` / `BLAZE_MAX_OPS_PER_KERNEL`) was not what resolved this: raising the fee-wait cap and letting the live planner's own search finish was sufficient, so the mask-sweep route (2^99 candidates on attention) was not needed and remains unswept.
3. **✓ Exercise the equivalence gate under autodiff.** DONE, 2026-08-25, rounds 3 and 4 — not merely unblocked. attention@257 and attention@258 both settled on non-reference plans and both verified bit-identical against the reference output. This closes the gap this item and the *"consequence for task 27"* callouts above named; the root `CLAUDE.md`'s task 27 should be re-checked against this rather than treated as still open on the training path specifically — it remains open on **live, non-benchmark** training runs outside this protocol, which this item never covered.

   The probe's zero-executions caveat is now historical. `run_training_job` still calls the probe twice at the end of every **smoke** run (measured 2026-08-24, all nine configurations, `deterministic: true, differing: 0`), and separately the probe now executes for real inside rounds 3 and 4's protocol runs, where its bit-identical verdict is what makes those two rounds' "verified" claim a checked fact rather than a construction guarantee.
4. **The MLP's window band was ±45.2% on 80 samples.** Still open — untouched by the 2026-08-25 work, which targeted attention and the width siblings rather than this band. Expected to tighten at ~555 samples in a 60-second window; unexplained until it does.
5. **New, from round 3: the cap-4 confirmation block is inconclusive and unrepeated.** Thermally contaminated mid-run (rates jumped ~15% for both the reference and the capped arm), recorded as such in `cc5d22f`'s body rather than discarded. Round 2's three non-overlapping ops-per-kernel pairs stand in as the cleaner cap-axis evidence in the meantime. Re-running cap-4 on a quiet machine would resolve it either way.

Deliberately out of scope: tuning any of these models. None trains to a useful accuracy by design, the learning rate is one value across three very different networks chosen for not diverging on any of them, and a tuned model would be a different graph.

---

## Place in the whole

This folder is `blaze-bench`'s fourth comparison branch and the only one carrying a backward pass; branches 1–3 live in `comparisons/` and measure forward graphs. It shares its source with `crates/blaze-baseline`, which is the constraint above. `scripts/run-real-workloads.sh` is its outer loop and owns the datasets, the `burn.toml` rewriting and the alternation. The root `CLAUDE.md` owns every result number and the verified ledger; `crates/blaze-bench/CLAUDE.md` owns this crate's shape; `crates/blaze-burn/CLAUDE.md` owns the planner these runs are watching.
