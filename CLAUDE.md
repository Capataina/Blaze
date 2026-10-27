# Blaze — folder memory

**Blaze: Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution.**

A standalone research repository testing whether GPU fusion plans should be **measured on the target device** rather than chosen by a static cost model, built against Burn/CubeCL in Rust on Apple Silicon.

`README.md` is the public face: what Blaze is, the class map, how to use it, how it works, its limits and prior art, written for any reader and kept true for months. On 2026-10-27 it replaced the long design document that used to sit there (the problem, the science, the full measurement protocol, the v1/v2/v3 system design); that document is still readable as `git show aac9743:README.md`, and the decision record below means it wherever it says "the README" before that date. **This file does not repeat the public README.** It carries the findings, the decision ledger, the laws, the verified-versus-assumed ledger, the traps and the risks.

> [!important] Git is initialised, and the decision record is a ledger again
> Version control exists, with `aab4554` (2026-08-23) as the first commit. The decision record below began as pre-git history, and from 2026-08-23 to 2026-10-27 it was closed, with new reasoning going only into commit bodies — the six planner defects, the vendor split, the generation counter, the N=1200 table. On 2026-10-27, when the project's tracker was retired, the record reopened as the Decisions ledger: **a decision gets a short entry here (question, what was chosen, what it beat, what would revive it) and its full episode in the body of the commit that carried it out.** Read `git log --format=full` for the episodes.
>
> The rest of this file — findings, the ledger, the laws, the traps, the risks — is maintained forward as normal, and the map plus the ledger are the two things that rot fastest.

---

## Where the project stands: concluded at 1.0.0, the write-up published

**BLAZE IS 1.0.0, AND THE PROJECT IS CONCLUDED AS A RESEARCH SYSTEM.** Every crate moved to `1.0.0` in one batch on 2026-08-25 (`6f1cffa`, both lockfiles regenerated), the owner crossing the one version gate this workspace reserves for explicit confirmation, in his own words, at the close of the measurement campaign. **Read that commit body rather than any paraphrase** — it is the canonical statement of what the version does and does not assert. The short form, because a reader of this file needs the shape before the detail:

```
what 1.0 ASSERTS        every question the project opened has a measured
                        answer — Burn's policy verified at the source, the
                        v1 gate passed on the bench, the runtime planner
                        selecting/settling/verifying on live training steps,
                        the equivalence gate firing under autodiff, and the
                        training-regime class map complete at one
                        architecture per class across ten architectures with
                        the planner finding all three classes unaided.
                        Evidence: 142 committed runs, a claims file with its
                        method, a 35-entry argument ledger

what it does NOT        one machine, one framework revision, forward-only
                        claims still scoped forward-only, the selection-time
                        confirm gate still open (see the closed queue's
                        findings below), and
                        the equivalence rejection branch still never fired on
                        hardware because no measured plan diverges. Recorded
                        boundaries of the claim, not defects in it
```

**The deliverable is published**: the public face of this work is the research write-up at https://capataina.dev/blaze/, which is why `blaze-gui` froze at 1.0.0 as a reference implementation rather than becoming the thing people are pointed at. Open work is the repository's GitHub issues (Planned work, below); where the project stands is those issues and the git log, never a status block in this file. The per-system progress bars this section carried until 2026-10-27 are retired for that reason.

**Under real training the class map is complete at one architecture per class** (2026-08-25): intermediate is witnessed by `moe` (13.2% past the best setting a stock user can choose), `attn@257` and `attn@258`; no fusion by `lstm_char`, the class's only witness under a backward pass; full fusion by the mlp family, the remaining attention shapes, `cnn` and `contrastive`. All six forward-only no-fusion members defect under training, and training produces its own no-fusion winner on a recurrent family the forward screens never flagged, so the class moved rather than emptied. The equivalence gate reached verified under autodiff on `attn@257`, `attn@258`, `moe` and `lstm_char`, and returned inconclusive on `cnn` r1 and `gpt_mini` (dropout means a plan chosen on the training graph need not alter the inference graph the probe runs). `crates/blaze-bench/CLAUDE.md` owns the class map, and `results/CLAUDE.md` keeps "fired" and "verified" apart.

**THE V1 GATE IS PASSED, AND THE LIVE PATH NOW WINS ON IT.** Two separate results, a day apart, and the second is the one that makes a product claim:

- **The gate (2026-08-23).** An intermediate fusion partition is the global optimum on an attention stack — faster than fusing everything *and* faster than fusing nothing, reproduced, at 7–17× the noise band, computing bit-identical numbers. Measured on the bench, which is the controlled instrument.
- **The product claim (2026-08-24, commit `65f1b00`).** The *runtime* planner now finds that intermediate on live training steps and beats stock Burn's **best** setting — the lucky correct guess — by 1.5% at N=1200 with the entire selection fee charged, 51.730 s against 52.510 s, widening every step after. Against the A/B a user actually runs to learn the right setting, Blaze wins all four workloads by 52–92%.

Both tables live in the decision record and are not duplicated here; the record entry owns them.

### The founding result matrix

Four architectures × two control axes. Every cell measured with the same protocol on Apple M5, Burn `0.22.0-pre.2` @ `2c06be35`.

**This is the founding argument, not the current membership.** The 4/4/4 sweep of 2026-08-24 measured four more architectures and three more shapes; `crates/blaze-bench/CLAUDE.md` owns that classification table and its provenance. Nothing below was revised by it — the sweep extended the set rather than correcting it, and the gap it could not fill is named under the closed queue's findings below.

```
architecture      fusion worth   merge axis              ops-per-kernel axis
                  (unfused vs                            (cap ops in one
                   Burn's pick)                           fused kernel)
─────────────────────────────────────────────────────────────────────────────
elementwise chain    +1411%      only 1 boundary —       monotonic: more is
                                 no space to search      always better
CNN                   +141%      ZERO boundaries —       flat beyond cap 2
                                 axis is empty
attention               +4%      ** INTERIOR OPTIMUM **  flat beyond cap 4
                                 -4.2%, beats both
                                 endpoints
residual MLP (w1025)   -19%      unfused wins outright   not tested
```

Two things this matrix establishes that no single measurement could:

**The value of fusion spans three orders of magnitude across architectures** — from +1411% (refusing to fuse the chain is catastrophic) to −19% (insisting on fusing the MLP at width 1025 is actively harmful). No fixed policy serves both, which is the argument for measuring rather than assuming.

**The two axes are not interchangeable.** Attention's win lives entirely on the *merge* axis — which blocks are allowed to join — and its ops-per-kernel axis is flat. The chain is the mirror image: its merge axis has nothing in it while the ops axis carries everything. A planner that controls only one axis would find nothing on half these workloads.

That matrix is the **bench's** verdict — the controlled instrument, one process per plan. The runtime planner reaches the same conclusions on live steps through a different mechanism (greedy forward rounds rather than exhaustive enumeration), which is why the two are reported separately and why the bench remains ground truth for the write-up.

The premise correction from the first sessions still stands and is the project's motivation: **Burn does not rank fusion partitions with a shape-blind score. It does not rank partitions at all** — it greedily maximises fusion, then picks which fuser implements each resulting block. See the decision record.

**The guard shipped on 2026-08-24, and the live claim is now "faster and correct".** The runtime path no longer selects on speed alone: once it settles on a plan of its own choosing, an equivalence check compares that plan's output against the framework's before the choice is kept, and a plan that changes the answer is abandoned permanently rather than warned about. Measured on the live path — attention, 900 steps, settled at step 506 on the intermediate, verdict **bit-identical**. The check is caller-driven, because the planner lives in a sync hook and has no access to the model: the application supplies a probe. An application that supplies none still gets selection and is *told* its choice is unverified, which is the one honest gap left and is reported rather than assumed away.

### The pinned revisions — every number must cite these

| What | Revision | Date |
|---|---|---|
| `tracel-ai/burn` at `vendor/burn-stock` **and** `vendor/burn-blaze` | `2c06be351006851d42fdb6df16b976f4a82d9747` | 2026-08-21 |
| `tracel-ai/cubecl`, pinned by Burn's own workspace | `48348968468e433235be3db6e7c344c34bc446c0` | via `vendor/burn-stock/Cargo.toml:225` — Burn's manifest, not Blaze's 17-line root one |
| Machine | Apple M5, macOS 26.5.2, rustc 1.96.0 | |

Burn's workspace version at this revision is `0.22.0-pre.2`, edition 2024. The clone is 109 MB with full history (3113 commits) — full rather than shallow, deliberately, because `git log` archaeology replaced the Discord question.

---

## The map

```
Blaze/
├─ README.md      The public face: what Blaze is, the class map, quick start, how it
│                 works, guarantees and limits, prior art. The earlier long design
│                 document it replaced on 2026-10-27 is `git show aac9743:README.md`
├─ CLAUDE.md      This file — findings, decision ledger, laws, glossary, risks,
│                 verified/assumed ledger, traps. Each decision's full episode lives
│                 in the body of the commit that carried it out
├─ justfile       `just test` (the workspace suite), `test-verbose`, `test-all`,
│                 `verify` (tests, clippy -D warnings, fmt --check), `build`
├─ Cargo.toml     Workspace root. members = crates/*, with TWO exclusions, for two
│                 different reasons. vendor/ — else cargo pulls Burn's ~30 crates in as
│                 first-party members. crates/blaze-baseline — it resolves `burn` from
│                 vendor/burn-stock while every other member resolves it from
│                 vendor/burn-blaze, and cargo cannot write two same-named packages at
│                 different paths into one lockfile. The baseline carries its own
│                 lockfile and builds with `--manifest-path`. That separation IS the
│                 measurement: patched-vs-pristine needs two binaries by construction
├─ Cargo.lock     Tracked, alongside crates/blaze-baseline/Cargo.lock — two lockfiles
│                 by design, per the exclusion above
├─ .gitignore     Written before vendor/ existed, deliberately: the one mistake that
│                 would be genuinely expensive is committing a whole Burn checkout
├─ burn.toml      Burn's runtime config, read from the working directory. THIS FILE IS
│                 THE EXPERIMENT'S INDEPENDENT VARIABLE — the driver scripts rewrite it
│                 between runs, because Burn's config is a process-global singleton.
│                 `[fusion] planner = "adaptive"` is the shipped opt-in switch
├─ patches/
│  └─ burn.patch  TRACKED, 807 lines. The whole Burn-side change. Regenerate from the
│                 PATCHED checkout — `cd vendor/burn-blaze && git diff >
│                 ../../patches/burn.patch`. Running that against burn-stock would emit
│                 an empty diff and destroy the patch, since burn-stock is pristine now
├─ scripts/       The measurement protocol's OUTER LOOP, and it now carries its own
│                 CLAUDE.md. Interleaving, alternation, repeat structure, which
│                 configuration each arm gets and the sample-to-verdict arithmetic
│                 all live here rather than in the Rust — the crates each time one
│                 thing under one configuration; this folder decides what is
│                 compared against what, in what order
│  ├─ setup-burn.sh                   reconstructs BOTH vendored checkouts from the
│  │                                  tracked patch alone, and refuses to continue if
│  │                                  the baseline has local modifications
│  ├─ compare-adaptive-against-stock.sh   branch 2: the three-arm fair fight
│  ├─ compare-patch-overhead.sh       prices the patch against pristine Burn
│  ├─ measure-crossover.sh            the two-point fit for fee and settled rate
│  ├─ measure-fusion-worth.sh         a screen: is fusion worth anything on this
│  │                                  workload at all, before a plan is hunted on it
│  ├─ screen-cut-count.sh             a screen, untimed: how many cut points even exist
│  ├─ sweep-batch-size.sh             the third axis — shape rather than plan
│  ├─ run-real-workloads.sh           BRANCH 4 — the same fight on a real training
│  │                                  run. Fetches and SIZE-VERIFIES the datasets
│  │                                  (Burn's MNIST loader has no checksum and its
│  │                                  existence-only cache gate poisons permanently
│  │                                  on a truncated download), then --smoke for
│  │                                  9 configurations or --full for the 27-run
│  │                                  settle-then-window protocol
│  ├─ rebuild-results-rollup.py       THE ROLLUP GENERATOR — scans every trace under
│  │                                  results/ and emits one row per summary into
│  │                                  all-runs-rollup.csv. No aggregation, idempotent.
│  │                                  Re-run it rather than hand-editing the rollup:
│  │                                  the file was the one committed artefact with no
│  │                                  reproducible builder, and that is the condition
│  │                                  that let a silent outlier exclusion survive
│  ├─ check_cross_arm_agreement.py    THE DRIFT CHECK — the two binaries share their
│  │                                  training code only BY SOURCE, so nothing at
│  │                                  compile time catches them drifting apart, and a
│  │                                  drift presents as a FUSION RESULT rather than as
│  │                                  an error. stock_full vs blaze_adaptive is the
│  │                                  same plan on different binaries and must agree
│  │                                  EXACTLY; stock_none may differ only at f32
│  │                                  accumulation-order magnitude
│  └─ sweep-ops-per-kernel.sh         THE SECOND AXIS — sweeps
│                                     BLAZE_MAX_OPS_PER_KERNEL across processes,
│                                     alternated for thermals. Needed because the
│                                     merge veto cannot subdivide a block, so on a
│                                     one-cut graph it searches a space of two
├─ data/          GITIGNORED. tiny-Shakespeare, fetched by run-real-workloads.sh.
│                 MNIST is NOT here — Burn's loader reads its own cache under
│                 ~/Library/Caches/burn-dataset, and the script seeds that instead
├─ design/       Visual-design artefacts and iteration records: the flame lab, the
│                 reference gifs and their ASCII corpus, and the record of eleven
│                 flame versions so none is re-walked — see design/CLAUDE.md
├─ research/      Dated external-evidence packets (literature surveys, candidate
│                 lists) — see research/CLAUDE.md. First packet: the 4/4/4
│                 fusion-policy candidates, 2026-08-24
├─ results/       MEASUREMENT EVIDENCE, one dated directory per measurement block —
│                 full-resolution JSON Lines traces plus the orchestrator logs that
│                 produced them. This is what the analysis in the commit bodies and
│                 the folder memories CITES. Since 2026-08-25 it also carries two
│                 DERIVED artefacts, so "never the analysis itself" no longer holds
│                 flatly: all-runs-rollup.csv (a mechanical transcription, one row
│                 per trace summary, no aggregation, regenerated by
│                 scripts/rebuild-results-rollup.py) and takeover-claims.md (the
│                 headline arithmetic, and the fact sheet the write-up and the
│                 website pages quote). Traces outrank both — see results/CLAUDE.md
│                 for the three-tier ranking and the quotability rules
├─ crates/        Blaze's own code — see crates/CLAUDE.md
│  ├─ blaze-core/     The planner. ZERO dependencies — see its own CLAUDE.md
│  ├─ blaze-burn/     The adapter, and the only crate that knows both sides
│  ├─ blaze-bench/    The v1 feasibility rig — see its own CLAUDE.md. Also owns
│  │                  `training/`, the three REAL training workloads, which is the
│  │                  only tree here carrying a backward pass and is shared by
│  │                  source with blaze-baseline
│  ├─ blaze-baseline/ The stock arm: the same workloads against PRISTINE Burn, so the
│                     patch itself can be priced. Excluded from the workspace
│  └─ blaze-gui/      The interactive research platform: an arithmetic simulator that
│                     replays the measured rates as a live race, with ZERO Burn
│                     dependencies. `cargo run -p blaze-gui --release`. Also runs
│                     headless (`--headless`, JSON Lines), reports its own layout
│                     with no window (`--layout-report`) and renders any page to a
│                     PNG offscreen (`--screenshot`) — see its own CLAUDE.md
└─ vendor/           GITIGNORED ENTIRELY. Reconstructed by scripts/setup-burn.sh
   ├─ burn-stock/    PRISTINE at the pinned revision. The BASELINE, never edited —
   │                 setup-burn.sh refuses to proceed if it has local modifications
   └─ burn-blaze/    Same pin, plus patches/burn.patch. The TREATMENT
```

Directories from the old README's planned layout were created only **when they held something**, and the planned ones that never did (`experiments/`, `visualisations/`, `paper/`) left the README with it on 2026-10-27. `results/` now holds something and appears in the tree above, as of 2026-08-25; `experiments/` still does not exist, because nothing has produced content for it.

---

## What is verified, and what is not

The single most useful thing in this file. A later session must not promote an inference into a fact.

### Verified against the pinned checkout (`2c06be35`) — source rows re-read 2026-08-23 session 2, two rows added 2026-08-24

Every row below was re-confirmed against `vendor/burn-stock` at the pinned SHA, not against GitHub. The paths are exact.

**Every `Where` path in this table is relative to `vendor/burn-stock/crates/`.** Written bare, they look broken to any reference checker and to any reader who tries to open one from the repository root — `vendor/` is gitignored, so nothing in Blaze's own tree carries those names. Prefix before opening.

| Claim | Where |
|---|---|
| The fusion cost model is `100×IO + 10×launch − 50×penalty`, hand-set, with the comment "Those could be tweaked eventually." | `burn-cubecl-fusion/src/engine/scoring.rs:56` |
| It counts I/O **operations**, not bytes — shape-blind and device-blind | same file, `calculate_score` |
| `FACTOR_SAVED = 100`, `FREE_OPS = 64`, `PENALTY_PER_OP = 0` on the router path | `burn-router/src/fusion.rs:199-201` |
| A placeholder score survives in-tree: `Some(_) => 100, // TODO : proper score calculation` | `burn-cubecl-fusion/src/optim/nhwc_relayout/fuser.rs:133` |
| `find_best_optimization_index` is an argmax over competing **fusers** on one block | `burn-fusion/src/search/block.rs:433` |
| `BeamSearchConfig` exists, `max_blocks` default 5, `max_explorations` default `None` | `burn-std/src/config/fusion.rs:53` |
| `FusionInspector` behind `#[cfg(feature = "test-util")]`, not `cfg(test)` | `burn-fusion/src/lib.rs:28-29`, used from the external `burn-backend-tests` crate |
| **Burn has NO plan-level ranking whatsoever** — the only score comparison in the entire fusion search path is the fuser argmax | see the decision record below; three independent confirmations |
| `merge_blocks` is greedy and deterministic — merges everything legal, returns Full/Partial/Fail, never ranks alternatives | `burn-fusion/src/search/merging.rs:37` |
| Burn's config is a **process-global singleton**; `set` panics on a second call | `cubecl-environment/src/config/mod.rs:126-128` |
| `CUBECL_AUTOTUNE_LEVEL` **does** bind on the Metal path | measured: `full` vs default changed fused timing 0.8749 → 0.8773 ms, i.e. it took effect and changed nothing |
| Burn builds and runs on Metal + fusion + autotune on this machine | `blaze-bench` runs; Apple M5, macOS 26.5.2, rustc 1.96.0 |
| **An alternative legal plan beats Burn's pick by 21.5%** at batch 1024 × width 512 on the 5-op MLP | reproduced twice (−21.31%, −21.51%) against a 1.3% band; not an autotune artefact |
| **An INTERMEDIATE partition wins** — result 2026-08-23, promoted to this table 2026-08-24. Was the project's central open question | Attention, `batch 8 × seq 256 × dim 256`, bench: the intermediate at 41.326 ms beats Burn's pick (43.149 ms, −4.22%) **and** the unfused endpoint (44.673 ms, −7.49%), so it is the global optimum rather than one endpoint in disguise. Every winning mask contains cut b4 and no losing mask does, which localises the effect to one **cut id** — note that this is weaker than it read until 2026-08-24, because a cut id was then shown to be a stream position and therefore a *class* of merge decisions rather than one, and attention's position 4 is heterogeneous across segments (`Matmul` 3×, `Add` 3×, `Reshape` 2×, `MaxDim` 1×), so which operation carries the win is **unattributed**; 7–17× signal-to-noise; reproduced (−3.98% ±1.19% discovery, −3.82% ±0.56% confirmation). Bit-identical logits to Burn's pick. Commit `070744d`; the record's gate entry carries the full table |
| **Plans CAN be switched inside one process** — promoted 2026-08-24, reversing the 2026-08-23 measurement | Fixed by a plan generation counter, not a cache clear: `patches/burn.patch` lines 224–263 (the control) and 690–741 (the parallel `generations: Vec<u64>` and the stale-generation filter in `find`). Measured across four alternating phases, 43.233 / 41.642 / 43.209 / 41.632 ms, −3.66% in-process against −3.82% cross-process, with accepted merges rising 21 → 51 to prove re-exploration. Commit `d606c7d`. `find` short-circuits at generation zero, so an unbumping process behaves exactly as stock |
| **The winner the RUNTIME path selects is numerically equivalent — on attention, at one shape** — promoted 2026-08-24, closing task 27. Read the scope line before quoting this | **What the gate does:** the live planner checks its chosen plan against the framework's before keeping it — predictions compared exactly, summary statistics at 1e-4 relative (the same `SelectionBudget` value the bench uses), non-finite treated as broken, rejection permanent rather than a warning. It is caller-driven because the planner lives in a sync hook with no access to the model: the application hands in a probe and `verify_settled_choice` drives it twice, once under each plan. **The distinctness half, which is the part that makes the verdict mean anything:** a dispatch tally is taken around each probe, so an unequal count is *positive evidence* the two probes executed different plans — without it an agreeing comparison would be indistinguishable from comparing a plan against itself, which is the failure this project has already hit three times. **Measured**, Apple M5, Burn `0.22.0-pre.2` @ `2c06be35` + patch, attention `b8 s256 d256 d4`: three live runs, four settles, **every verdict bit-identical with the plans observed to execute differently**. A 900-step run settled at 506; a 6,000-step run settled at 691, had drift reopen selection at 5691 (exactly the 5,000-step horizon), re-settled at 5996 and was re-verified automatically. **Scope, stated because it bounds the claim:** one architecture, one shape, the *winner* only rather than every candidate, and the rejection branch has never fired on hardware because no real plan measured here diverges — it is proven at unit level only. 18 unit tests in `blaze-burn`. **Extended under autodiff on 2026-08-25** (`cc5d22f`), which had until then been the standing gap: on a real training step with a backward pass, `attention@257` settled on the intermediate `[0 1][2 3][rest]` in all three repeats and `attention@258` settled at step 7077, every verdict bit-identical with the plans proven distinct. That widens the regime the row covers from forward-only to training. **Rounds 6 and 7 (2026-08-25) then widened the architecture scope too**: the gate reached VERIFIED on `moe` (bit-identical, both repeats) and on `lstm_char` (within rounding at 9.51e-10 / 1.16e-10 relative — the accumulation-order signature of running unfused, both repeats), with the plans observed to execute differently in each. So "attention shapes only" no longer bounds this row. What is still unchanged: **winner only** rather than every candidate, and the **rejection branch has still never fired on hardware**. One further limit measured rather than inferred — on `gpt_mini` the gate returned INCONCLUSIVE, because dropout means a plan chosen on the training graph need not alter the inference graph the probe runs, so the two probes dispatched identically and the agreement establishes nothing |
| **The backward pass DOES emit into the same fusion stream** — promoted 2026-08-24 from the unverified table, where it had been the project's oldest inferred claim | Measured by counting the merge boundaries the planner's own discovery window finds, forward-only against a real training step (forward, cross-entropy, backward, Adam) on the same three architectures. The counts do not merely rise, they rise by an order of magnitude, and the CNN's rises **from zero** — a graph with no merge decision at all forward-only offers sixteen once the backward pass is in it. `scripts/run-real-workloads.sh --smoke`, traces in the smoke output. Two caveats travel with it: this establishes that the backward pass *fuses* and offers merge decisions, not that any of them is worth taking, and the counts below are one run each rather than a repeated measurement.<br><br>`cnn 0 → 16 · mlp 5 → 51 · attention 5–8 → 99` |
| **The patch is free when it is not used** — RE-PRICED 2026-08-24 against the patch currently in the tree, superseding the `9ab838d` figure that predated `a524711` and `5f62693` | Adaptive off, the same plan forced in both builds, attention `b8 s256 d256 d4`, driven by `scripts/compare-patch-overhead.sh`. Overhead −0.13% / −0.01% at 10 rounds and −0.14% / +0.01% at 22 rounds — two independent runs agreeing to within **0.02 percentage points**, which is the uncertainty that applies to a difference and is far tighter than either run's own band. **|overhead| ≤ 0.14%**, an order of magnitude under the smallest effect the project claims. Commit `7bd0a18`. Two caveats travel with it: the ±0.3% band did **not** move when rounds were more than doubled, so it is a machine resolution floor rather than a sampling artefact; and the run was taken with a GPU-rendering application present that could not be stopped. Validity check, which the script does not perform — within *each* binary the forced `none` plan sat 3.4% above forced `full`, matching attention's known +3.53% gap, so the configuration genuinely bound |

### NOT verified — do not treat as fact

| Claim | Status |
|---|---|
| That the 21.5% result generalises beyond that one shape | One shape, one graph, f32, one device. Its neighbours at 512/768/1280 showed nothing like it |
| That the runtime path's winner is equivalent **when no probe is supplied** | The gate is caller-driven: an application that supplies no probe still gets adaptive selection and is told the choice is unverified. That is honest reporting rather than a verified state, so it stays here. The bench always supplies one |
| Burn's maintainers have not already tried plan-level measurement | Searched: `git log -S find_best_optimization_index`, message greps, and a TODO sweep of the whole fusion decision path. **Found nothing either way.** Burn's commit bodies are squashed one-liners with no reasoning, so absence here is weak evidence. The Discord question was **killed by decision** — see the decision record |
| The "~8% throughput cost" figure | One user's report on CUDA. Motivating anecdote for the sibling project, not measured here |
| Timing numbers in the README | **The figures the 2026-10-27 README quotes** (13.2% on moe, 19.6% and the 3.4% loss on lstm_char, 4.9% on attention@257, the 691/5,691/5,996 drift run) **were checked against the repository by the drafting pass's two independent checkers, not re-traced to `results/` row by row when the README landed.** The older design document at `aac9743` mixed real figures with labelled illustrative placeholders (its line 615, "tuning cost 220 ms — illustrative"). Treat any README figure as unverified until traced to this file, a commit body, `results/` or `crates/blaze-bench/CLAUDE.md`, the provenance-carrying homes |

---

## Decision record

Chronological, because several of these reversed earlier positions. The early entries are long because they were the git history until git existed; entries from 2026-10-27 onward, and the ones back-filled that day from the retired tracker (the last seven before Rejected), are short ledger entries whose episodes live in commit bodies.

### 2026-08-23 — the project was validated before being accepted

The original concept arrived as a 69-section document. Rather than building it, the premise was checked against Burn's actual source. It survived, and improved: the cost model is *worse* than the document claimed, because it counts operations rather than bytes and therefore cannot see tensor size at all.

Three claims in the original document were **wrong and are corrected in the README**:

1. *"Burn commits to one plan with no search."* It searches. The gap is in the ranking.
2. *"`find_best_optimization_index` picks a fusion plan."* It picks among *fusers* bidding on the same block.
3. *"Exposing alternative plans is step 6 of Phase 0."* Burn has no alternative-partition machinery at all. Building it **is** the project, not a preliminary.

Also corrected: the document proposed persistent guarded caching as a contribution. **CubeCL already has a persistent autotune cache.** What it lacks is a guard covering alignment, stride and contiguity — its `checksum` covers code identity and its `bounds` field is optional and size-only.

### 2026-08-23 — scope cut, from 69 sections to a gated three

The original plan front-loaded architecture and deferred measurement. Inverted: the gate comes first, and the CUDA arm, oracle mode, ablation matrix and nine research questions all sit downstream of it. Rationale in the README.

### 2026-08-23 — the correctness work was folded in, then deliberately split back out

A combined project was proposed: fix Burn's unsound autotune cache keys (a *proven* problem, with filed bugs) as phase 1, then the fusion planner (an *unproven* opportunity) as phase 2, unified by a shared contract mechanism. The argument for combining was that it derisked the whole thing — the correctness half guarantees a result even if the fusion gate fails.

**Caner rejected the combination, and was right.** An upstream bug belongs upstream; wrapping it inside a research repo contorts Blaze's scope to manufacture a safety net. The two are different artefacts with different risk profiles.

**The consequence was named and accepted:** Blaze now has no fallback. If the v1 gate fails, Blaze becomes a negative-result write-up rather than the system in the README. Caner accepted this explicitly. Do not quietly re-add the correctness work to hedge — that decision has been made once.

The autotune work is tracked as **CAP-235** and is the pivot target if the gate fails.

### 2026-08-23 — file issues upstream, never pull requests

If the work produces upstream-relevant findings, they are filed as **issues with reproductions**, not PRs. An issue cannot be rejected; a PR reintroduces exactly the acceptance anxiety this project's standalone framing exists to avoid. The OSS-contributor credential is already banked (burn PR #4894, A-FINE, merged). A PR is optional, later, and never blocking.

### 2026-08-23 — the name

`Blaze: Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution`. Two words added to the original title so that the contract/guard layer belongs in the name rather than reading as a side quest.

**"Verified" was considered and rejected** for the title. In systems and PL it implies formal proof; this project does empirical differential measurement. Using it invites a question the project cannot answer and puts it on the back foot. Same reason "soundness" stays in prose and out of the title. Revive only if the project ever grows an actual proof.

### 2026-08-23 — no empty scaffolding

The original document's full directory tree is a destination, not a starting point. Directories appear when they hold content. Structure that exists for imagined future content is the failure the Craftsmanship bar names directly.

---

### 2026-08-23 (session 2) — the premise was corrected: Burn does not rank plans *at all*

The single most important finding so far, and it changes what the README argues.

The README's motivation says Burn "ranks fusion plans with a shape-blind score, so it sometimes ranks wrong". **That is false as written.** There is no ranking of partitions to be wrong. Three independent confirmations against the pinned checkout:

1. A grep for every score comparison across `burn-fusion/src/search/` and `src/stream/execution/` returns exactly one: `block.rs:443`, inside `find_best_optimization_index`.
2. That argmax ranges over `optimizations: &mut [Box<dyn OperationFuser<O>>]` — competing *fusers* (elementwise vs matmul vs reduce) bidding on one already-formed block. It never sees an alternative partition.
3. Partitions come from `merge_blocks` in `merging.rs`, which is greedy and deterministic: it merges everything it legally can. The one other `score` that looked like a plan comparison, at `optimization/stream.rs:629`, turned out to be inside `#[cfg(test)] mod tests` — a test helper.

So the accurate claim is: **Burn greedily maximises fusion, then picks which fuser implements each resulting block.** The famous cost model chooses an implementation and gates fuse-versus-don't per block; it never chooses a partition.

This is a *better* motivation than the original — there is genuinely nothing there, not even a crude ranking — but the README's premise paragraph needs rewriting to say it. It also moves the patch target: intercepting `find_best_optimization_index` changes which fuser wins, **not** which partition runs. The lever for partitions is `merge_two` / block formation.

### 2026-08-23 (session 2) — the Discord question was killed permanently

Decided by Caner: no asking maintainers whether plan-level measurement has been tried. The reasoning is that an async dependency on strangers sits on the critical path with no known latency, and the answer may never come.

The accepted cost: the one risk source-reading cannot rule out — that maintainers tried this and rejected it for a reason that never reached the code — is now simply accepted, in the same spirit as the no-fallback bet.

The partial replacement, which is better than nothing and entirely under our control: the full clone gives `git log -S`, message greps and closed-PR archaeology. That was run and **found nothing either way**. Burn's commit bodies are squashed one-liners with no reasoning, so this is weak evidence rather than a clean negative.

### 2026-08-23 (session 2) — the first workload was too small to answer the question

Built, measured, and replaced. Worth recording because the failure was invisible until measured.

The first MLP was `matmul → relu → matmul → relu → matmul`. Five operations. It ran and produced clean numbers, and it was the wrong instrument twice over:

- **Almost no legal partitions**, so "does an intermediate plan win" was unanswerable by construction.
- **Matmul-dominated**, so fusing everything beat fusing nothing by only 1.10% at 64×512. That figure is a *ceiling* on what any plan chooser could ever recover there.

The rule this produced, now recorded in `crates/blaze-bench/src/networks/CLAUDE.md`: **before hunting for a better plan on a workload, measure what fusion is worth on it at all.** If fused-versus-unfused is inside the noise band, that workload cannot answer the question no matter how good the chooser is.

Replaced by a residual feed-forward stack — LayerNorm, Linear, Gelu, Linear, residual add, ×depth — which has reductions, joins and long elementwise chains, and therefore an actual plan space.

### 2026-08-23 (session 2) — the measurement instrument was rebuilt twice on evidence

Two instrument defects were found by measurement rather than by reasoning:

**Observation contaminated the measurement.** Turning Burn's fusion logger on to stdout to read the plan back moved the median from 0.4886 → 0.6828 ms and took the noise band from 8.5% → 22.5%, because the writes land inside the timed region. Plan readback and timing are now separate run modes, never one run doing both.

**Min/max was a useless noise band.** It reported ±8.5% on a run whose interquartile spread was 1.5%, because with a few dozen samples the extremes are unstable. A threshold that swings 5× on re-measurement cannot gate a decision. Replaced with half the p5–p95 spread.

The combination of a bigger workload and median-of-medians across alternating processes took the band from ±8.5% to **±0.22%** — roughly a 40× improvement in resolution, and the difference between being able to see a 1% effect and not.

### 2026-08-23 (session 2) — a 21.5% gap was found, reproduced, and survived its confound

On the original five-operation MLP at batch 1024 × width 512, **not fusing beat Burn's fused pick by 21.5%**.

- Reproduced: −21.31% in the first sweep, −21.51% in a dedicated confirmation run.
- Against a 1.30% band — a 16× signal-to-noise ratio.
- Structured rather than isolated: neutral at 512 and 768, inverted at 1024, then *fusion wins* by 21.5%, 18.7% and 10.6% at 1280, 1536 and 2048. The fused path jumps 0.679 → 0.876 ms between batch 768 and 1024 while the unfused path stays flat until 1280.
- **Not an autotune artefact.** At `CUBECL_AUTOTUNE_LEVEL=full`, which disables shape bucketing, the fused path measured 0.8773 ms against 0.8749 ms at default — unchanged. This also settles the open question of whether that variable binds on Metal: it does.

What this licenses and what it does not: it demonstrates that Burn's fuse-everything policy is sometimes badly wrong, on a real shape, measurably. It does **not** demonstrate that intermediate partitions are worth searching, because "unfused" is an endpoint rather than a middle. Both endpoints are legitimate candidates in Blaze's own candidate set, so this is a genuine win for a chooser — but the project's distinctive claim needs the middle.

### 2026-08-23 (session 2) — the plan space was enumerated exhaustively, and only the endpoints matter *on this graph*

The strongest result of the session, and it is partly negative.

Instrumenting `merge_two` to announce every **accepted** merge showed that on the residual MLP at width 1025, Burn makes only **8 accepted merges at 5 distinct boundaries: {2, 7, 9, 11, 12}**. That is a plan space of 2⁵ = 32 partitions — small enough to time every single one rather than sample.

All 32 were timed, 3 rounds × 12 samples each, alternating. The masks were confirmed to genuinely change the partition first (fused-block counts 262–272, unfused-op counts 860–1013, accepted merges 8 → 0 as the mask fills).

```
unfused (endpoint)        96.67 ms    -17.84%   ** the winner **
best intermediate        117.12 ms     -0.46%   inside its 1.64% band
Burn's pick              117.66 ms    baseline
worst intermediate       119.64 ms     +1.68%
```

**Not one of the 30 intermediate partitions beat Burn's pick past its band.** They span a range of about 2%, clustered tightly around the baseline, while the unfused endpoint sits 18% below all of them.

Because the space is *exhausted* rather than sampled, this closes the question for this graph rather than leaving it open. The honest statement: on the residual MLP at width 1025, the fusion plan decision is effectively **binary** — fuse maximally, or do not fuse — and the middle is irrelevant.

**A structural caveat that bounds the claim.** Vetoing merges controls *block merging only*. Even with all 8 merges vetoed, 262 blocks remained fused, because the fusers still fuse *within* each block. So the enumerated space is the block-merge space, not the whole partition space; a second axis sits below it, reachable only by also constraining each fuser's operation acceptance. What is exhausted is one axis, and it is the axis Burn's own merge machinery exposes.

### 2026-08-23 (session 2) — two instrument defects were caught by refusing to trust a positive result

Both are recorded because each produced a *plausible* number that would have entered the record as a finding.

**The stride veto was a dud, for a reason worth remembering.** `BLAZE_VETO_STRIDE` vetoed boundaries where `position % stride == phase`, on the assumption that block positions were spread across the graph's ~580 operations. They are not: the real boundaries are {2, 7, 9, 11, 12}, all tiny. The modulus almost never landed on one, so strides 2/3/4/6/8 produced fused-block counts of 262/264/264/264/264 — near-identical plans. The four "intermediate wins" it reported at ~1.2% were an artefact. **Guessing where the decision points are is not a substitute for instrumenting where they are.**

**A control must be more sensitive than the effect it licenses.** The zero-mask inertness test passed with a gap of +0.25% against a band of ±1.67%. That is not evidence of inertness at the 1.2% scale the sweep then claimed. Any invariant test must resolve better than the smallest effect that will be claimed through it, and the first one did not.

Two candidate wins from the earlier config sweep also failed reproduction — `blocks3` went 1.81% → 1.17% (inside band) and `blocks10` went 1.55% → 0.19%. Only the straddle result survived, and it strengthened: 18.09% → 18.95%.

### 2026-08-23 (session 2) — THE GATE IS PASSED: an intermediate partition is the global optimum on attention

The result the project exists to find, on the architecture theory predicted it would appear in.

On a 4-block attention stack (`batch 8 × seq 256 × dim 256`), vetoing a specific merge decision produces a partition that is faster than **both** endpoints. 12 alternating rounds × 20 samples:

```
plan     cuts vetoed        median      band     vs Burn's pick
mask48   b4+b5            41.326 ms    0.46%       -4.22%
mask18   b1+b4            41.338 ms    0.25%       -4.20%
mask50   b1+b4+b5         41.502 ms    0.54%       -3.82%
mask34   b1+b5            42.627 ms    0.33%       -1.21%
mask2    b1               42.783 ms    1.66%       -0.85%  (inside band)
mask0    Burn's pick      43.149 ms    0.56%       baseline
unfused  fuse nothing     44.673 ms    0.37%       +3.53%
```

**The ordering is the claim**: intermediate (41.3 ms) beats fuse-everything (43.1 ms) beats fuse-nothing (44.7 ms). A measured chooser wins 4% here that neither endpoint could reach.

**What makes this credible rather than a lucky cell** is the structure across neighbours, which is why they were included. Every mask containing cut **b4** wins by ~4.2%; every mask without it does not. The effect is attributable to one identifiable merge decision rather than smeared across the mask space. Signal-to-noise runs 7× to 17× depending on the mask.

It also reproduced and strengthened: the discovery run gave −3.98% at ±1.19%, the confirmation −3.82% at ±0.56%.

**Why attention and not the others** — this was predicted before it was measured, from the operator-fusion literature: nested matmuls are reported to degrade under full fusion (the GCN/GraphSAGE finding), and attention is exactly `matmul → softmax → matmul` with a reduction in the middle. The reduction is the hardest legal fusion boundary, since it cannot emit an output until it has consumed every input, so fusing across it forces the whole `[batch, seq, seq]` intermediate to stay live. That is the textbook place for register pressure to bite, and it is where the win turned up.

### 2026-08-23 (session 2) — the winning plan is numerically identical, verified

The last gap between "this partition is faster" and "this partition is faster *and correct*", now closed.

Fingerprints of one attention forward pass, same seed so the weights are identical and the fusion plan is the only variable:

```
plan       logit sum        mean|logit|    predictions   finite
mask0      71.643312286     0.252321389    119789        true    Burn's pick
mask50     71.643312286     0.252321389    119789        true    -3.82% winner
mask48     71.643312286     0.252321389    119789        true    -4.22% winner
mask18     71.643312286     0.252321389    119789        true    -4.20% winner
unfused    71.643301276     0.252321397    119789        true
```

**Every winning intermediate plan is bit-identical to Burn's pick** — not merely within tolerance, identical to all printed digits. The 4.2% is free.

The unfused endpoint differs by `1.10e-5` absolute, `1.54e-7` relative. That is essentially f32 machine epsilon (`1.19e-7`) and is the expected signature of a different accumulation order, not a defect. Per-row argmax is identical across all five plans, which is the bar that actually matters: rounding may move a logit, it must never move the answer.

A useful side effect: the bit-identical fingerprints between `mask0` and the vetoed masks are independent evidence that the Blaze patch changes *which operations are grouped* without perturbing the arithmetic — which is what a partition control is supposed to do and what a buggy one would not.

### 2026-08-23 (session 2) — the cost-of-measurement objection, computed rather than feared

Raised as a possible v2 killer, and retired after doing the arithmetic from measured numbers rather than guessing.

Attention runs at 43.095 ms per sample over 5 forward passes, so ~8.6 ms per pass. Selecting among 7 candidate plans at ~10 iterations each is 70 iterations, or 0.60 s. Against a 4.2% saving that is a **break-even of about 14 seconds of training**.

The sharper version, which Caner supplied and which is correct: **during training the measurement iterations are real training steps.** They update weights and make progress like any other step, so the cost is not their full duration but only the *penalty* of running them under a suboptimal plan — roughly 70 × 4% × 8.6 ms ≈ 24 ms, putting break-even under a second.

This is the difference between a synthetic benchmark, which discards its warm-up, and a training run, which does not. The consequence for scope: anyone training long enough to care about a 4% throughput difference trains for orders of magnitude longer than selection costs, and anyone training for two minutes should flip the flag by hand. A guard that estimates selection cost from the first few iterations and declines to search on short runs is a cheap policy, not a research problem.

### 2026-08-23 (session 2) — what each architecture actually showed

All four measured with the same protocol. The spread is the point: **the value of fusion varies by more than three orders of magnitude across architectures**, which is itself an argument that a single fixed policy cannot be right for all of them.

```
architecture        fusion worth    best plan            what it teaches
elementwise chain      +1411%       fuse everything      fusion is enormous here; only
                                                         1 merge boundary, so the merge
                                                         veto has nothing to search
CNN                     +141%       fuse everything      ZERO merge boundaries — Burn
                                                         does not merge blocks at all on
                                                         convs, so this axis is empty
attention                 +4%       INTERMEDIATE         the interior optimum
residual MLP              -19%      fuse nothing         Burn's policy is actively wrong;
                                                         confirmed three times
```

The two extremes bracket the argument neatly. On the chain, refusing to fuse costs 15×. On the MLP at width 1025, insisting on fusing costs 19%. No fixed policy can serve both, which is the case for measuring.

### 2026-08-23 (session 2) — the merge veto reaches only one of two axes

Discovered by measurement, and it bounds every negative result recorded above.

Vetoing merges controls **which blocks join**. It cannot subdivide a single block, because within-block fusion is decided by the fuser's own operation acceptance. Two consequences, both measured:

- The elementwise chain is fused into essentially **one block**, so the merge veto found one boundary and a plan space of two — on the workload where fusion is worth 1411%.
- The CNN produced **zero** accepted merges, so the merge veto is completely inert there.

A second control was therefore added: `BLAZE_MAX_OPS_PER_KERNEL`, patched into `burn-cubecl-fusion/src/engine/fuser.rs`, which closes a fuser once it has accepted a given number of operations. That is the axis the register-pressure mechanism actually lives on — every extra fused op extends the lifetime of temporaries and partial sums until values spill to local memory.

**So "no interior optimum" on the chain and the CNN means only "none on the merge axis".** Those workloads have not yet been searched on the axis where theory says their optimum would be.

### 2026-08-24 — branch 2 measured: 1 win, 3 losses on raw time, 4 wins on what it actually costs to find out

The comparison that makes the product claim, run properly after two false starts. Equal work both sides, same step count, no warm-up for either arm, Blaze charged its full selection cost.

```
scenario     stock full   stock none      blaze    vs best    vs A/B
attention     17.797 s    18.100 s     17.675 s     -0.7%     -50.8%
mlp1025       48.680 s    40.447 s     41.167 s     +1.8%     -53.8%
cnn            5.669 s    13.212 s      6.166 s     +8.8%     -67.3%
chain          1.366 s    16.392 s      2.667 s    +95.2%     -85.0%
```

**Two columns, two different questions, and the second is the honest one.** `vs best` grants the stock user a free correct guess — it compares against whichever setting turned out to be right. `vs A/B` charges them what learning actually costs, which is running both configurations, and Blaze wins every scenario there by 50–85%.

The mlp1025 row shows why the distinction is not rhetorical. Blaze correctly picked unfused, so its settled rate matches `stock_none` and it stays a constant 0.7 s behind **forever** — there is no crossover against a lucky guess. Against *finding out*, it wins immediately and permanently. Both statements are true; only one describes a user who does not already know the answer.

### 2026-08-24 — selection cost is dominated by the worst candidate, and the chain proves it

The 95.2% loss on the elementwise chain is a real defect and is recorded as one.

```
chain per step    fused 3.4 ms      unfused 41.0 ms     12x worse
sampling          ~30 steps of the unfused candidate
waste             30 x 41 ms = 1.23 s
observed gap      2.667 - 1.366 = 1.30 s
```

The waste accounts for essentially the entire gap. The planner keeps measuring a plan it could have dismissed after three samples, and it does so for the same fixed window it gives every other candidate.

So **selection cost is not a property of the workload, it is a property of the worst candidate in the space.** That explains why attention looks fine and the chain looks catastrophic despite both enumerating a small space: the chain's unfused endpoint is 12x slow, and attention's worst is a few percent.

The fix is successive halving, standard in hyperparameter search: sample everything briefly, drop candidates already far outside the running best, give survivors progressively longer windows. Tracked separately. The guard on it is that "far outside" must mean *far* — three candidate wins at 1.81%, 1.55% and 1.20% in this project evaporated on reproduction, and the symmetric error of dropping a real winner for being slightly behind early is just as available.

### 2026-08-24 — the crossover, derived rather than run

Selection is paid once; the saving is paid every step. So the comparison depends entirely on training length, and a single short run answers the wrong question.

Solved from two measured points on the same binary, attention:

```
  S + 400·P  = 17.675 s
  S + 1400·P = 61.327 s
  -----------------------
  P = 43.65 ms/step   (Blaze settled rate)
  S = 0.214 s         (selection cost)

  stock full           44.49 ms/step
  advantage             0.84 ms/step  (1.9%)
  crossover  N* = 214 / 0.84 = 254 steps = ~11 seconds of training
```

Projected: ~8.2 s saved at 10,000 steps, ~84 s at 100,000, ~9.1 minutes on an eight-hour run. This is how long-training claims should be made — from measured per-step rates and a measured selection cost, with the arithmetic shown — rather than by running an eight-hour job twice.

**Honest limits.** The direct N=400 comparison is 0.7% against a run-to-run spread of about 0.8%, so it is suggestive rather than established; the two-point fit is the stronger signal. And the 1.9% here is well below the 4.22% the bench resolves on the same workload, which is the runtime path's known sensitivity gap rather than a disagreement about the underlying effect.

### 2026-08-24 — successive halving landed, and the fee collapsed where predicted

Selection cost is a property of the worst candidate, so the fix is not to sample the worst candidate for the same window as everything else. A pilot rotation (~5 steps each, 3 usable samples) now runs first; anything more than 50% behind the running best is dropped before the full 10-step × 3-pass windows begin. The 50% threshold is deliberately enormous — three ~1.5% "wins" in this project's history evaporated on reproduction, so a drop rule near single digits risks culling a real winner on three noisy samples.

Branch 2 rerun with halving as the only change (N=400, 3 repeats, same protocol as 2026-08-24's first table):

```
vs stock's lucky guess     before      after     mechanism
attention                   -0.7%      -0.6%     unchanged — win holds
mlp1025                     +1.8%      +0.8%     nothing culled (duds ~22% behind,
                                                 under the cutoff — correctly kept)
cnn                         +8.8%      +2.1%     2.3×-slow unfused culled at 5 steps
chain                      +95.2%     +27.9%     12×-slow unfused culled at 5 steps
```

Every loss is now a sub-half-second one-off fee (chain 0.38 s, cnn 0.12 s, mlp 0.33 s). The vs-A/B column improved everywhere (chain −85% → −90%). The chain's percentage stays visually large only because 400 chain steps total 1.3 s — the fee is fixed while the denominator is tiny.

### 2026-08-24 — the runtime sensitivity gap was four defects, and the live path now finds the intermediate

The biggest correction of the session. The runtime path's failure to see attention's 4.22% was recorded as an inherent sensitivity limitation ("it rides on executions it does not control"). Wrong — it was four specific, fixable defects in the adapter, each found by refusing to accept a plausible-looking result:

1. **Discovery armed after the evidence was gone.** The merge recorder started on the first hook firing — at sync, *after* step 1 — while Burn's main exploration, where nearly every merge is accepted, happens during step 1. Proven with `BLAZE_LOG_MERGES`: the old 4-step window caught boundaries {2,3} of 8, so the planner enumerated a 2-candidate space that never contained the winner and "kept the framework's plan" was the only reachable verdict. The recorder is now armed at `install()`, before any execution, and records through the whole warm-up.
2. **The pilot compared cold candidates to warm ones.** Sampling began at step ~3, charging kernel compilation and autotune to whichever candidates rotated first; the halving cull read the inflation as hopelessness and killed most of a 33-candidate space including the known winner (settled at step 73 where the pilot alone needed 165). A `Warming` state now blocks all comparison until two consecutive 8-step windows agree within 10% (cap 300 steps).
3. **The gate judged means by the wrong yardstick.** The decision compares means of ~30 step intervals; a mean's uncertainty is its standard error — √n ≈ 5× tighter than the raw per-step p5–p95 band the old gate used. A 4.2% difference could never clear the raw band, yet the mean it moved was resolvable all along. New gate: 3× the standard error of the mean difference (3σ because up to 2ⁿ candidates are tested per selection — multiple comparisons make phantom winners a guarantee at looser thresholds), plus a majority-of-rotated-passes check that cancels shared thermal drift, plus a "finalist round" that continues sampling only the top two when a result lands between 1σ and 3σ.
4. **Exhaustive enumeration is exponential and a live run cannot pay it.** Full-window discovery found 8 boundaries on attention → 2⁸ candidates → selection still running at step 3,000. Above 5 discovered cuts the planner now runs greedy forward selection: round 1 tries the reference, each single cut, and unfused; the round's winner seeds the next round; selection ends when the reference holds. Linear per round. Known limitation, stated in the code: an interaction where only a *pair* of cuts wins while each single does nothing would be missed — the exhaustive bench remains the instrument for that, and on everything measured so far winning sets are built from individually-winning cuts.

**Result, reproduced twice:** the live path chose an intermediate partition (`[0 1 2 3][4 5 6 7 8]`, settled ~step 646) and beat stock-full 76.33/76.68 s vs 78.15/78.51 s at N=1800 — ~2.3% with the full selection fee included, on the path that had never beaten anything.

Two follow-on defects surfaced the same day by re-running the other workloads against the fixed discovery, and both were fixed on their measurements:

- **Selection waited for evidence it already had.** The wider space pushed mlp1025's selection past a 400-step run's end — it never got to lock in its 19% unfused win, running at stock-full pace instead. Sequential testing fixed it: a decision check now runs at every pass boundary, with the classic early-look guard (5σ and unanimity across completed passes, against the final look's 3σ and majority). A 19% effect proves itself in one pass; a 4% effect fails the early bar and correctly continues. Measured: mlp settling moved from step 511 to step 121, same winner.
- **Exhaustive enumeration was then retired from the runtime entirely.** At five boundaries the exhaustive space is 33 candidates where greedy rounds need seven, and for zero or one boundary the two construct identical sets — so the exhaustive path bought nothing at any size the runtime meets. Always-greedy now; the bench keeps the exhaustive space as ground truth.

Final verified state, all four workloads through the final binary: attention picks the intermediate (settle ~446, 75.80 s vs stock-full 78.51 at N=1800, −3.5% fee included); mlp1025 picks no fusion (settle 121; at N=1200: 120.67 s vs stock-full 141.61 (−14.8%) and lucky-guess 117.26 (+2.9%, a ~3.4 s one-off fee)); chain and CNN keep Burn's plan with sub-second fees. One anomaly parked, not claimed: blaze's settled unfused rate on mlp (85 ms/step marginal) appears faster than stock's `max_explorations = 0` path (97.7 flat) — possibly the hard-disable avoiding config-path overhead; needs alternating runs before it is anything.

Blaze-core was explicitly exonerated: the bench drives core's own protocol to the 4.22%/5.3× result, core's 23 unit tests pass, and all four defects lived in the adapter's observation of Burn. Open gap recorded as a task: the runtime path still selects on speed alone and never fingerprints its winner — the bench fingerprints every candidate; the live path needs its equivalence gate before the claim is complete.

### 2026-08-24 — the definitive branch 2 table, N=1200, final binary: attention beats even the lucky guess

Run after all six planner fixes landed, at the length where selection amortises (N=400 sat below the new crossover and under-sold every scenario). Two repeats, medians, no warm-up for either arm, Blaze charged its full fee:

```
scenario     stock full   stock none      blaze    vs best    vs A/B
attention      52.510 s     54.296 s    51.730 s    -1.5%     -51.6%   BLAZE WINS
mlp1025       145.070 s    116.744 s   120.861 s    +3.5%     -53.8%
chain           3.764 s     54.132 s     4.574 s   +21.5%     -92.1%
cnn            18.375 s     43.315 s    19.021 s    +3.5%     -69.2%
```

The headline moved: **attention now beats stock's best setting outright with the whole selection fee included**, and that gap widens every step past 1200 — the first time the live path has beaten a lucky guess rather than merely the A/B cost. The three losses are one-off fees in absolute terms: cnn 0.65 s, chain 0.81 s, mlp 4.1 s. Chain's percentage stays large only because 1200 chain steps total 3.8 s. Against the A/B a real user runs to learn the right setting, Blaze wins every scenario by 52–92%. These rates are the provenance data the GUI simulator bundles.

### 2026-08-24 — what a Blaze "loss" actually is, decomposed

Raised by Caner against the branch 2 table's "1 win, 3 losses" framing, and the framing was the sloppy part. Blaze's total cost is exactly two terms with opposite characters:

```
blaze total = selection fee (one-off) + settled rate × steps

settled rate   can never lose: Burn's own pick is always in the candidate
               set, so refusing to beat Burn means choosing Burn. Worst
               case is a tie on rate.
selection fee  the only thing Blaze can ever lose, and it is bounded.
```

So the genuinely-bad cases are exactly the ones where the fee never gets repaid: training shorter than the crossover (~11 s of training on attention), and — until successive halving landed — a catastrophic candidate bloating the fee (the chain). There is no case where Blaze settles on a worse plan than stock. Downside bounded at the fee, upside grows with every step.

The raw-time "losses" in the branch 2 table are all the fee measured against a user who was gifted the correct setting for free.

### 2026-08-24 — the GUI is an interactive research platform, not a dashboard

Caner's vision, dictated 2026-08-24 in two passes and recorded here at full depth so none of the direction is lost (task #24). These are stated as initial thoughts, open to expansion — but the framing, the tab structure, the chart list, the opening-page content, the warm-up trick and the lightweight constraint are all explicit direction, not inferences.

**The framing, in his words rephrased minimally:** the entire app *is* the interactive research. Instead of a reader having to write code or run our scripts to test Blaze, they launch the app and everything is there — they interact with the research itself, watch Blaze win *and lose* against different options in real time, and read explanations of why it is winning or losing as it happens. The audience reaction it is built for: "oh yeah, you can really *see* this."

**The opening page is a readable abstract, not a menu.** First thing shown: a summary of the research — classical Burn does this; our solution does this instead; the expected result is this; the cases where you would want Blaze; the cases where Blaze does not make much sense. The honesty is deliberate and load-bearing: the app documents where Blaze loses with the same prominence as where it wins, exactly like the branch 2 table does.

**The opening animation is also the thermal warm-up.** The machine must be warmed before any comparison lane starts, or the first lane measured pays the cold-start penalty and the comparison lies. Caner's move: make the warm-up *be* the opening animation, so presentation time and thermal control are the same seconds. No lane ever starts cold.

**Three lanes, and the app opens on the best one — not lane order as narrated.** Numbering below is narrative order; the app's default tab is lane 3, because an app must open on its strongest material, not its worst:

```
lane 1  user guessed RIGHT   stock on the correct setting vs Blaze adaptive.
                             Blaze loses by the selection fee and the lane
                             shows it honestly — this is the anti-hype lane
                             that makes the other two credible
lane 2  user guessed WRONG   stock on the incorrect setting vs Blaze adaptive.
                             Blaze blows past it and the gap widens without
                             limit for as long as the run continues
lane 3  user CANNOT be right stock full ‖ stock none ‖ Blaze adaptive, three
        (the DEFAULT tab)    columns, on a workload where an INTERMEDIATE
                             partition wins. Both stock columns lose because
                             stock cannot express the winner at any setting.
                             Blaze finds it and overtakes both
```

**Layout: the columns do not take the whole app.** The live columns sit above; the lower portion of the window is charts, graphs and infographics describing what is going on as it goes on:

- **Cumulative training time, live.** Blaze's line starts flat (it has done no training while stock is already stepping) then behind, then visibly steeper — the viewer watches the slope difference before the lines cross.
- **The crossover prediction, drawn before it happens.** Total time is linear in steps (`total = fee + rate × N`, the measure-crossover.sh arithmetic), so from the first ~tens of steps the app fits each lane's line, extends all of them forward, and marks the intersection. At step 40 the viewer already sees the step at which Blaze will overtake — then watches the real lines reach it. Prediction first, confirmation live: the project's whole "derive it, then verify it" method as an animation.
- **Latency per step**, where the plan switch effects and the settled rates are visible directly.
- **Accuracy**, standing evidence that the faster plan computes the same answer — the equivalence claim rendered rather than asserted.
- **Explanations beside the numbers**: why the current lane is winning or losing, in plain words, drawn from the same category logic the planner already reports.

**Lightweight is a hard constraint.** No heavy engine in the background. The GUI is a pretty front-end over what the code already does — every number it displays already exists in the planner's and bench's output. It renders; it does not measure.

**The app stays agent-pilotable.** Explicit direction, 2026-08-24: having a GUI must not make the app something only a human at a screen can drive. Everything a viewer sees in a lane — the run, the columns, the chart data, the crossover fit — is also reachable through CLI flags (or similar), the way blaze-bench already is, so the agent can run and verify the exact scenario a human watches. Practically this is the lightweight constraint restated: if the GUI is a renderer over data the code already emits, then a headless mode is just printing that same data — and it doubles as the test surface, because a lane that cannot run headless cannot be verified by anything but eyeballs.

Open questions he explicitly left open: exact tab count (more lanes may earn a place), which workloads each lane runs, and how far the platform expands. Build order unchanged: after the runtime sensitivity gap closes (#26), because the default lane's adaptive column currently cannot find the intermediate on the live path.

**Pivot, 2026-08-24 (same day, settled in the design conversation): the GUI is an arithmetic simulator, not a runner.** The lanes never execute training. Every column is computed from the project's measured numbers — per-architecture, per-shape settled rates, selection fees, planner-state timelines — and drawn as if running. His reasoning, which is correct: the app exists to showcase a proven result, not to re-prove it; simulation makes three columns "run" simultaneously with zero GPU cost, allows 1×–25× speed control, pausing, and reconfiguring shapes on the fly — none of which a real run could offer. What this buys and binds:

- **Provenance is the honesty contract.** The simulator reads a bundled measurements file generated from real bench runs (rates, fees, decisions, stamped with machine + Burn revision). Measured shapes are labelled measured; custom shapes interpolate and are labelled as estimates. The chrome says "simulated from measured rates". The full evidence lives in the paper (planned for the personal website's paper section — tracked on Linear; LinkedIn posts to follow), not in the app.
- **Page 6 becomes the Experiment Designer**: choose an architecture (or compose ops), set width/depth/batch/seq, then watch full vs none vs adaptive race under the model. The interactive-research-platform promise, deliverable only because nothing real runs.
- **The stack choice survives**: egui confirmed (Bevy was only ever an example; Tauri declined). Launch via `cargo run -p blaze-gui`.
- **The three v1 lanes stay** as hard-set configurations; the Matrix page grows with the 4/4/4.
- **Fusion itself gets animated**: looping op-block animations showing what no fusion / full fusion / an intermediate partition *is* — with the intermediate reshuffling into a different legal partition on each loop, so the space's variety is visible without words.
- **The landing page is long, skimmable, animation-first**: one continuous prose arc (abstract → story → conclusion, no hard sections), carried by infographics so the gist lands by looking, not reading.
- Ignition/warm-up survives as the brand moment, shortened — with no real training behind the lanes, its thermal function is gone and it no longer gates anything.

### 2026-08-23 — Burn is pinned to its development tip, at one revision

Chosen: the development tip at `2c06be35`. Rejected: both released versions. Because: the premise was verified by reading the development branch, and the fusion engine had just been reshaped, so an older tag guaranteed a mismatch between the research and the code. Accepted cost, named up front: the patch rots and every measurement is scoped to its revision. Revives: never.

### 2026-08-24 — two vendored Burn checkouts, pristine and patched, never one

Chosen: two, both rebuilt by `scripts/setup-burn.sh`. Rejected: one checkout, the original arrangement, whose pristine copy was patched by accident and contaminated the only baseline. Because: comparing patched against unpatched needs two binaries by construction, and Cargo's refusal to record one package at one version from two paths is correct. The property that failed: **a control that shares a build with the thing it controls is not a control.** Revives: never.

### 2026-08-24 — no deeper fork into Burn's fusion internals to manufacture more wins

Chosen: the patch stays small and the search space stays Burn's. Rejected: a deeper fork. Because: the premise was wrong (Burn is not resisting adaptive planning, it never built it), a probe of the proposed direction found the space flat, and a larger fork rots faster and blows open the candidate space, destroying the bounded fee. The two properties any expansion must keep: the one-line opt-in and the bounded fee. Revives if: evidence that interior optima hide systematically behind a boundary the current patch cannot express.

### 2026-08-25 — the thesis is reframed to two narrow claims after real training

Chosen: two narrow claims, intermediate partitions no Burn setting can express, and the planner finding both extremes unaided. Rejected: the insurance thesis, which quoted a distribution of outcomes across the three classes. Because: the project's own data killed it; nearly every forward-only "no fusion wins" case changed class under a backward pass. A framing that quotes a distribution is hostage to it. The fallback condition set at the time (one genuine no-fusion win under production training) was met on the last candidate of the last round, `lstm_char`. Revives: never; the replacement is better founded.

### 2026-08-25 — the explorer is not ported to another GUI toolkit

Chosen: no port; the effort was abandoned and the deliverable redefined as the written argument on the website. Rejected: porting, which would have cost as much as the previous feedback rounds while reopening every solved problem. The record of this was wrong for six days: the reason first written down ("it was only a demonstration, so it did not need to be perfect") was a rationalisation built afterwards. What actually happened, confirmed from three sources including contemporaneous transcripts, is that the layout kept breaking, the effort was given up, and the deliverable was redefined after. A reason more defensible than the real one survives because it is reasonable, and this one was later cited back against the author's accurate memory. Revives: never.

### 2026-08-25 — the explorer is frozen at 1.0.0 as a reference implementation

Chosen: frozen permanently. Rejected: continued investment as a co-equal deliverable. Because: the people this is for do not run software, so the public face is the written page. The fit test it produced: does this change what the project can honestly claim, or only how impressive the claim sounds? Revives: never.

### 2026-08-25 — every crate crosses 1.0.0 in one change

Chosen: every crate to 1.0.0 in `6f1cffa`, on the owner's explicit confirmation. Meaning: the research question is answered within its stated scope, not that the software is ready for others to depend on.

## Rejected, with revival conditions

Keeping these so they are not re-argued in three months.

| Rejected | Why | What would revive it |
|---|---|---|
| Folding the autotune-key fix into Blaze | Different artefact, different risk profile; contorts scope | Nothing — decided and accepted 2026-08-23 |
| "Verified" in the project name | Implies formal methods the project does not do | An actual proof layer |
| Building the full `crates/` tree up front | Empty folders are not progress | Content that needs a home |
| ~~Starting with architecture rather than measurement~~ **RETIRED 2026-08-24** | The premise was unproven, so architecture-first risked months on a dead gap | Its revival condition — "gate passes" — has fired. The gate passed 2026-08-23 and v2's architecture was built immediately after, which is the decision working as designed rather than being overturned |
| Claiming novelty of measurement-based fusion selection | FusionStitching (2020) and others got there first | Nothing — the honest claim is the *setting*, not the technique |
| Claiming Blaze improves model accuracy | Fusion changes rounding, not mathematics; any gain is seed noise | Nothing. See the control-variable section of the pre-2026-10-27 README, `git show aac9743:README.md` |
| Upstream PR as part of this project | Acceptance risk the standalone framing exists to avoid | A maintainer explicitly inviting one, after the fact |

---

## Laws: what the project will not violate, and why

These are the project-wide invariants. The Traps section below holds the measurement mechanics (sync before timing, interleave plans, noise band first); these are the rules those traps produced.

- **A candidate is never timed until the plan is confirmed to have actually changed, by observation.** The characteristic failure here is an experiment that runs cleanly while varying nothing; it happened five times by five mechanisms (the *silent-success class*). Violation: confirmation after the measurement, or inferred from configuration differing. Selection's runtime path still relies on a statistical threshold as a stand-in, which is this law incompletely applied and is recorded as such.
- **A control is re-run, never cited.** A later change silently made a control describe code that no longer existed, leaving published numbers on an expired measurement.
- **A difference inside the noise band is unmeasured, not small.** Every reported margin carries its noise band; anything under about 2% is reproduced separately before it counts. Two wins evaporated on reproduction under this rule.
- **A number is published with its method and its committed run, or not at all.**
- **Every claim states the machine and the pinned Burn and CubeCL revisions.**
- **A win is published beside its loss**, in the same place, never in a detail section.
- **A derived figure is labelled as derived.** No long run was executed; every long-horizon figure is arithmetic on measured per-step rates, and scope travels attached to the figure because quotation strips qualifiers.
- **Instrumentation never shares a region with timing.** Logging inside a timed region inflated a median by about 40% and tripled the noise band.
- **The word "verified" is never used for what Blaze does.** To this audience it means machine-checked proof; the method is empirical differential testing.
- **A new component arrives with working behaviour in the same change.** In a project whose output is an argument, an empty component is a false claim about what was built.
- **An illustration never shares a resource with the measurement it illustrates.** That is why the explorer simulates from measured rates instead of replaying GPU work.
- **`blaze-core` takes no dependencies.** The whole decision procedure must stay testable without a GPU or Burn.

## Glossary: the private vocabulary the README does not carry

The README's key concepts carry partition and plan, fusion class, selection fee, crossover, equivalence gate and noise band.

- **Merge boundary / cut point**: a place where Burn had a genuine choice whether to join two groups; their count sizes the search space, and the backward pass multiplies it by about ten.
- **Veto mask**: the bench instrument that forces a partition by forbidding named merge boundaries; a measurement device, not part of the shipped product.
- **Settled rate**: per-step speed after selection; compared against stock with the fee charged separately and in full.
- **Takeover point**: how far into a run the per-step advantage has repaid the fee.
- **Headroom / the gate**: whether any alternative plan beats Burn's by a real margin; the v1 gate, passed on 2026-08-23.
- **Drift / drift horizon**: the run changing under a settled choice; the shipped detector reopens selection when the settled rate drifts past a 5,000-step horizon.
- **Contract / guard**: the validity conditions (alignment, stride, dtype, layout, device, size) attached to a cached winner; built in `blaze-core`, not wired in.
- **Silent-success class**: the project's name for an experiment that ran cleanly and never varied what it claimed to vary.
- **Branch 1 / 2 / 4**: the measurement arms: patch overhead, adaptive against both stock settings, and real training workloads.
- **Argument ledger**: the numbered ledger of claims for the write-up (35 entries at close).

## Risks: what can still go wrong, and the trigger for each

- **The patch stops applying to current Burn.** Trigger: ordinary upstream work, especially further reshaping of the fusion engine; a matter of when. Claims stay true of `2c06be35`; the artefact stops being re-runnable.
- **A reader finds a headline figure that does not reconcile with the archive.** Trigger: careful reading, the exact audience. This happened internally three times, each caught by an independent read rather than self-review; the measure that works is another independent read.
- **The equivalence gate's rejection path fails when it finally matters.** Trigger: a plan that genuinely computes different numbers, never yet seen. Inducing a divergence deliberately would close this and was never done.
- **A derived figure is quoted as observed.** Trigger: anyone summarising the write-up.
- **The write-up is never read.** Trigger: nothing happening; no distribution has been done beyond listing it on a public profile.
- **The explorer's decorative reference material is not licensed for public use.** Trigger: showing `blaze-gui` publicly. Fallback recorded: regenerate the effect from self-produced footage.

---

## Traps

**The measurement traps are the ones that will actually bite**, because each produces a confident number that is wrong rather than an obvious failure.

- **Timing without an explicit device sync measures nothing.** GPU work is asynchronous; wall-clock around a dispatch times how fast Rust enqueues work.
- **Never measure plans in blocks** (`P0×100`, then `P1×100`). Thermal throttling on a laptop makes that a measurement of the cooling curve. Interleave and randomise.
- **Measure the noise band before measuring any difference.** Run one plan against itself ~20 times. Any gap smaller than that spread is unmeasured, not small.
- **Confirm the plan actually changed before timing it.** Use `FusionInspector` and the kernel dispatch count. A "different plan" issuing the same dispatch count changed nothing.
- **The sync-point trick contaminates its own measurement.** Forcing a readback between operations does chop the graph without a patch, but the sync's cost lands inside the number. Smell test only.
- **Forward-only covers roughly a third of a training step.** Screening result, never the published claim — and as of 2026-08-24 it is no longer only a caveat about *magnitude*. The real training workloads measured the backward pass adding an order of magnitude more merge boundaries (cnn 0 → 16, mlp 5 → 51, attention 5–8 → 99) and the runtime planner then keeping Burn's own plan on all three, where forward-only it wins on two. A forward-only verdict does not transfer to a training step even in its **sign**.
- **Two Burn checkouts, not one.** A single modified checkout compared against remembered numbers shares autotune caches and build artefacts, and the baseline stops being reproducible.
- **Gitignore the Burn checkout, track the patch.** Ignoring a modified checkout means the Burn-side work is saved nowhere and dies with the disk.
- **Burn moves fast in exactly this code.** A fusion search-engine refactor shipped recently. Pin revisions; expect the integration to rot; prefer speed over thoroughness on the integration layer.

### Traps confirmed by walking into them (2026-08-23 session 2)

- **Observation contaminates the measurement.** Turning Burn's fusion logger on to stdout to read a plan back moved the median from 0.4886 → 0.6828 ms and took the noise band from 8.5% → 22.5%, because the writes land inside the timed region. Plan readback and timing are separate runs, permanently.
- **A "different plan" is frequently the same plan.** `max_blocks = 1` produced a byte-identical partition to the default on the small MLP — same `score=410, 3 ops`. Timing them would have yielded a confident number about nothing. Confirm the plan changed *before* timing it.
- **Min/max is not a usable noise band.** It reported ±8.5% on a run whose interquartile spread was 1.5%; with a few dozen samples the extremes are unstable. A threshold that swings 5× on re-measurement cannot gate a decision. Use half the p5–p95 spread.
- **A workload too small to have a plan space cannot answer the question**, and looks fine while failing. The first MLP was five operations and matmul-dominated, capping recoverable headroom at ~1%. Measure what fusion is *worth* on a workload before hunting for a better plan on it.
- **Burn's config is a process-global singleton** — `set` panics on a second call, so the *configuration* genuinely cannot be changed mid-process, and every `burn.toml`-driven comparison is still across processes with the thermal interleaving living in the driver script. **The plan-switching half of this trap was fixed on 2026-08-24 and no longer applies** (generation counter, commit `d606c7d`): the runtime path switches partitions inside one process without touching config, which is what makes selection on live training steps possible at all. Do not read the singleton as a bar on in-process plan switching — that inference was true for one day and cost a design decision.
- **`flush` and `sync` are both required and neither is sufficient.** Burn's fusion backend buffers operations to build optimisations; GPU execution is async on top of that.
- **A shell redirect opens its target before the script's own `mkdir` runs.** Cost one failed sweep.
- **Two sessions working this repo at once share one git index, and `git add -A` steals the other one's work.** Observed three times on 2026-08-24, when a GUI redesign fleet and a `blaze-bench` architecture session ran concurrently. The failure is not a merge conflict and nothing errors: one session stages everything in the tree, commits, and the *other* session's in-flight files land inside a commit whose subject describes something else entirely. One commit titled about five batch-1 architectures contained nothing but the GUI screenshot instrument; the reasoning written for the swept-up work then had no diff to attach to. The cost is permanent even though no code is lost, because nobody greps the log for work the subject never mentions, and a blame walk lands on a message about a different subsystem. **That diagnosis was incomplete, and 2026-08-24 proved it twice in a row.** Staging by path is necessary and is not sufficient, because the index is shared and `git commit` with no pathspec commits *the index* rather than what this session put in it. Two distinct mechanisms defeated by-path staging within twenty minutes:

```
the other session had already staged its work  ->  a by-path `git add` here
                                                   adds to THEIR index, and the
                                                   commit takes the union

the other session unstaged and restaged        ->  a window of seconds between
between this session's `add` and `commit`          `add` and `commit` that no
                                                   staging discipline can close;
                                                   the commit took ONLY their
                                                   files, under this session's
                                                   subject
```

**The form that is actually safe is `git commit -F <message-file> -- <paths>`.** The pathspec form reads the working tree at the named paths and ignores the index entirely, in one operation with no window. Reach for it by default in this repository.

**But the pathspec form has a blind spot of its own, proven twice on 2026-08-25: it only matches paths git already tracks.** A brand-new file inside a named directory is silently omitted — exit 0, no warning — so a commit can report success while shipping a tree that does not build (`7466a43` declared `pub mod schedule_learning_rate;` with the module's file never committed; repaired in `62fc80d`). New files therefore need `git add <the new files>` *first* and the pathspec *after* — the two are complementary, not alternatives — and the post-commit `git show --stat` check is a **count against the intended file list**, never a glance at familiar names.

**It has one blind spot, and it cost a commit on 2026-08-25: the pathspec form only matches paths git already knows about.** An *untracked* file inside a named directory is silently omitted and the commit still succeeds. `7466a43` named `crates/blaze-bench/src/training` as a pathspec, committed the eight tracked files under it, and left `schedule_learning_rate.rs` — a new file — out. The same commit's `mod.rs` declares `pub mod schedule_learning_rate;`, so **a checkout of that SHA cannot compile**: `E0583, file not found for module`. The build, the 55 passing tests and the 12/12 smoke in its body were all true of the working tree and none of them was true of the commit.

So a commit that adds a NEW file needs `git add <the new files>` first, and the pathspec form after. The two are complementary rather than alternatives — `add` makes an untracked file visible to the pathspec, and the pathspec still protects against the shared index.

The check that catches it is the one already prescribed below, run properly: **`git show --stat` against the file list you intended, counting.** Eight files landed where nine were intended, and the missing one was the subject of half the commit message. Reading the stat and recognising the names is not enough; the count has to be checked.

The remaining check is unchanged and still earns its place, because it is what caught both attempts: **read `git show --stat` after committing against the file list you intended**, rather than trusting that the commit succeeded. Recovery while nothing is pushed is `git reset --soft` followed by `git restore --staged <the other session's paths>`, which returns their work to the working tree untouched.

---

## Operating manual

- **`README.md` is canonical for what the project is, for any reader.** This file is canonical for findings, decisions and laws; the GitHub issues are canonical for open work. When the README and this file disagree about *what the project is*, the README wins; about *what was measured or decided*, this file wins. Fix the disagreement rather than living with it.
- **`just test` before a commit, `just verify` before a checkpoint.** The suite needs `vendor/` reconstructed first (`./scripts/setup-burn.sh`), because `blaze-burn` and `blaze-bench` resolve Burn by path. There is no CI workflow: the suite needs a Metal GPU that GitHub's hosted runners are not known to provide, and a cold Burn build on a macOS runner would cost hundreds of the private plan's minutes per run.
- **Update this file in the same change that makes it stale.** Especially the verified/unverified ledger — promoting a row from unverified to verified is the single most valuable edit anyone will make here.
- **A decision gets a ledger entry here and its episode in the commit body.** The entry is short (question, chosen, rejected, because, revives); the commit that lands it carries what was tried, measured and believed. The two say different things, so they cannot drift into two versions of one account. A decision that changes a Law edits the Law in the same change.
- **Every number gets its provenance.** Which machine, which Burn revision, which autotune level, how many samples, and the noise band it was measured against. A figure without those is not a measurement.
- **British English**, matching the rest of the portfolio.
- Blaze is a **standalone research repository**, not a Burn fork and not a Burn contribution. Keep the intellectual core visibly in `crates/`, and keep Burn-side changes to integration hooks.

---

## Findings that closed the old next-actions queue

The numbered next-actions list this file carried until 2026-10-27 is retired with the project's tracker. Its finished items (the live-path equivalence gate, the 4/4/4 sweep, the GUI simulator, the real training workloads, the write-up) are in the commit log, the training-regime detail is owned by `crates/blaze-bench/src/training/CLAUDE.md` and `results/CLAUDE.md`, and what the list established that no other file holds is kept here.

**The selection path still times candidates without first observing that they differ.** The verification gate observes that its two probes dispatched differently, but selection relies on a 3σ threshold as the stand-in, the weaker instrument by which the stride veto once produced four wins at about 1.2%. `blaze-core` already owns `confirm_plan_changed` and the Burn patch already exports the tally; this is the first Law above incompletely applied.

**The mlp1025 unfused-rate anomaly is parked, not claimed.** Blaze's settled unfused rate on mlp1025 reads about 85 ms/step against stock's `max_explorations=0` path at 97.7, with a hard-disable that avoids config-path overhead as the hypothesis. Measured in blocks it is a thermal curve; it needs alternating runs before it is anything, and until then it makes Blaze look better than it has earned.

**The forward-only intermediate row still has one member, and its gap is specific.** Both reduce-then-broadcast leads (squeeze-excitation, the GroupNorm tower) measured full fusion on both axes and are spent; the remaining gap needs a graph posing alignment or a reduction between two matmuls that is neither an MLP nor attention. Every cell of that matrix is a property of the forward graph, and it is kept apart from the training-regime class map on purpose, because the sign flip between the two regimes is the finding. `crates/blaze-bench/CLAUDE.md` owns the table.

**Use `--veto-boundaries`, never `--veto-mask`, to force a plan under a backward pass.** `should_veto_merge` tests `boundary < 64` before consulting the bitmask, while attention under a backward pass discovers 99 boundaries out to position 197, 57 of them unreachable by any mask, so a mask sweep finding nothing is indistinguishable from a winning cut out of range. Cut positions are stream positions and do not map onto the forward-only ones under a backward pass, so a forced plan is an exploration tool, never a replay of a forward-only winner.

**The live-path equivalence sleeper is closed, and what replaced it is smaller.** The old one was real: the project had verified equivalence *on the instrument that was never going to ship* and left it unverified on the path a user runs, where a wrong-but-faster plan would have looked exactly like a win in every number in this file. That gate now exists and the live path's winner measured bit-identical. What remains is a reporting property rather than a hole — verification is caller-driven, so a probe that is never supplied yields an *unverified* choice, said in those words, and the bench always supplies one.

**The instrument question is settled twice over.** The bench's noise band on the residual MLP is ±0.22% within a run and ±0.5–0.7% across alternating rounds. The runtime path's separate resolution problem — it could not see attention's 4.22% — was closed on 2026-08-24 by gating on standard error rather than raw spread, and was six defects rather than an inherent limit.

## Planned work

Open work is this repository's GitHub issues, `gh issue list -R Capataina/Blaze`, and the private board, `gh project item-list 4 --owner @me --query 'repo:Capataina/Blaze is:open'`.

---

## v2 — blaze-core, as built

**This section was a plan and is now mostly state.** It is kept as one section because the design reasoning is still the best explanation of *why* the crates are shaped this way; each subsection now says what shipped and what did not.

### Step 0 was the gate, and it resolved in the favourable direction

**Asked 2026-08-23, answered 2026-08-24: yes, plans can be switched inside one process.** The original measurement — four alternating phases at 42.976, 42.922, 43.002 and 43.311 ms, a 0.30% spread on plans known to differ by 4% — was correct about stock Burn, which explores a graph once, caches the plan, and never reconsults the mask.

The fix is a **generation counter, not a cache clear**, and the reasoning is worth keeping because it is the kind of choice that gets re-litigated. `ExecutionPlanStore<O>` is owned by `MultiStream` on the fusion server's background thread, so clearing it from a caller's thread needs a channel and a round trip, while a relaxed atomic is readable from anywhere and compares where the lookup already happens. It is safer: clearing frees plans an in-flight execution may still hold, whereas bumping only makes future lookups miss. And it is smaller — the generation lives in a `Vec<u64>` parallel to `plans` rather than as a field on `ExecutionPlan`, keeping the patch off every construction site of that struct, which is the difference between a hook that survives Burn's refactors and one that breaks on the next. Full reasoning in `d606c7d`; the source is `vendor/burn-blaze/crates/burn-fusion/src/stream/store/base.rs`, with the `reset` that prompted the alternative at `stream/execution/policy.rs`.

The favourable branch of the old decision table is therefore the one taken: **candidate evaluation is interleaved at milliseconds each rather than one process per candidate, thermal drift cancels properly, and the guard layer drops from a v2 blocker to a v3 concern** — because a process no longer re-measures from scratch on every start.

### What blaze-core owns

Six responsibilities, held centrally so a newly added architecture cannot get them wrong — every one of them was got wrong by hand at least once during v1. Five are built; the sixth is built in core and not yet wired on the live path.

1. **Enumerate** — built, and it grew a second mode the plan did not anticipate. The bench keeps the exhaustive 2ⁿ space as ground truth; **the runtime now always runs greedy forward rounds instead** (`enumerate_forward_round`), because exhaustive enumeration is exponential and a live run cannot pay it — 8 boundaries on attention meant 2⁸ candidates with selection still running at step 3,000. At five boundaries greedy costs seven candidates against 33, and at zero or one boundary the two construct identical sets. The accepted miss, stated in the code: a *pair* of cuts that only wins together. Every winning set measured so far is built from individually-winning cuts.
2. **Measure** — built, and rebuilt on its own measurements. Warm-up gating (a `Warming` state blocking all comparison until two consecutive 8-step windows agree within 10%, capped at 300 steps), flush and sync, rotation, and successive halving with a deliberately enormous 50% cull threshold.
3. **Verify** — built in core (`verify_plan_equivalence`), used by the bench, and **since 2026-08-24 reached by the live path too** (task 27, closed). The two paths verify at different scopes on purpose: the bench fingerprints every candidate, because a candidate costs it one deliberate forward pass, while the live path verifies the **winner** — the only plan whose arithmetic reaches the user — because its candidates are the application's own training steps. No core code changed; `OutputFingerprint::compare_to` was already public and already carried the doctrine.
4. **Select** — built, gating on 3× the standard error of the mean difference rather than raw spread, with a majority-of-passes check and a finalist round, plus sequential testing at every pass boundary under a stricter early-look bar.
5. **Guard** — `guard/define_validity_contract.rs` and `guard/check_contract_holds.rs` exist. Its urgency was set by Step 0 and Step 0 resolved favourably, so it is a v3 concern rather than a v2 blocker.
6. **Report** — built (`describe_plan_outcome`), and its output is what the GUI simulator will bundle as provenance.

### Crate layout

Four crates, not three — and the core is looser-coupled than the plan asked for:

```
crates/
├─ blaze-core/     the planner. ZERO dependencies — an empty [dependencies].
│                  The plan said "burn-ir ONLY, to avoid a cycle with
│                  burn-fusion"; writing it showed even that was unnecessary,
│                  because everything the planner needs from outside (apply a
│                  candidate, run, sync, fingerprint, report what ran) fits
│                  behind one trait the CALLER implements. So it cannot be
│                  broken by a Burn refactor it never references, it unit-tests
│                  against a fake runner with no GPU — which is where a subtle
│                  selection bug would otherwise be invisible — and the same
│                  planner could target another framework via one trait.
│                  23 unit tests pass
├─ blaze-burn/     the adapter, and the ONLY crate that knows both sides.
│                  The dependency arrow points this way deliberately: vendored
│                  Burn takes no path dependency on any Blaze crate, it defines
│                  a hook and an empty slot this crate fills at startup
├─ blaze-bench/    the v1 rig, now also a consumer of the core
└─ blaze-baseline/ NOT in the original plan. The stock arm — the same workloads
                   against pristine Burn, so the PATCH ITSELF can be priced. If
                   the patch costs anything, the "framework's own pick" arm is
                   Burn-plus-overhead and every speedup is measured against a
                   handicapped opponent; a 1% patch cost turns a claimed 4.2%
                   win into a real 3.2% one. Excluded from the workspace, with
                   its own lockfile, for the two-`burn`-packages reason in the
                   map above
```

Files inside `blaze-core` are named for the work they do, as planned, and the set grew: `enumerate_partition_space`, `measure_candidate_plans`, `verify_plan_equivalence`, `select_winning_plan`, `describe_plan_outcome`, plus `confirm_plan_changed`, `summarise_timing_samples` and `track_selection_drift`, and a `guard/` subfolder for the contract definition and its check.

### The vendor split, done

The Blaze patch had been applied to `vendor/burn-stock`, which exists to be the untouched baseline — a modified baseline silently stops being a baseline while the resulting numbers look fine. **Corrected on 2026-08-24 in `d606c7d`**, and the arrangement is now:

```
vendor/burn-stock    pristine at 2c06be35            the BASELINE, never edited
vendor/burn-blaze    same pin + patches/burn.patch   the TREATMENT
```

`burn-blaze` was created by a local clone rather than a second 109 MB download. `scripts/setup-burn.sh` reconstructs **both** from the tracked patch alone and refuses to continue if the baseline has local modifications, which is the failure worth making loud. The patch is verified to apply cleanly to a fresh pristine clone — that is the README's reproducibility claim.

The earlier reasoning that v1 needed only one checkout was right for v1: both arms shared a binary, and sharing it removed a variable rather than adding one. It stopped being right the moment stock Burn was compared against Blaze Burn, which is exactly what `blaze-baseline` and branch 2 do.

### The user experience, shipped

No model code changes. One line in `burn.toml`, and it is live rather than intended — `blaze-burn/src/lib.rs:43` reads `config().fusion().planner.is_adaptive()`, and a configuration without it makes installation a no-op:

```toml
[fusion]
planner = "adaptive"
```

The device constructor, the network and the training loop are untouched. This is preferred over a new device type because an existing project opts in and reverts by editing one line, and because the fusion configuration already lives in this file.

### Build order, as executed

```
0. cache-invalidation spike        DONE  d2bc722 measured the blocker,
                                         d606c7d removed it
1. re-clone burn-stock, burn-blaze  DONE  d606c7d, plus setup-burn.sh
2. blaze-core: the four verbs       DONE  ea0c318 — "the planner that refuses to
                                         time two plans until it has proved they
                                         are different"
3. blaze-bench consumes the core    DONE  979e021 — all four hand-measured
                                         conclusions reproduced through it
   the adaptive runtime arm         DONE  9ab838d, then a524711 (the hook moved to
                                         sync — it had been timing enqueues) and
                                         5f62693 (six defects, the live path finds
                                         the intermediate for the first time)
4. the guard layer                  DEFERRED to v3 — step 0 resolved favourably,
                                         so it stopped being a v2 blocker
5. the 4/4/4 architecture sweep     OPEN — candidates and mechanisms gathered in
                                         research/ (9688b56), and the two
                                         strongest intermediate-category leads
                                         BUILT and smoke-tested in 7762a67
                                         (squeeze-excitation, group-norm tower).
                                         Neither is classified, so the
                                         intermediate row still has one member;
                                         the sweep itself is not run
```

Everything still open lives in the repository's GitHub issues (Planned work, above), which is the single queue.

---

## Place in the whole

Blaze sits in the systems-plus-ML corner of the portfolio, alongside the merged Burn A-FINE contribution (PR #4894) that established familiarity with this codebase, NeuroDrive's differential testing and numerical kernels, and the tModLoader profiler's instrumentation work.

Its open work is this repository's GitHub issues and the private Personal Projects board (Planned work, above). The Linear cards it was once tracked under, CAP-234 for Blaze and CAP-235 for the upstream autotune-key work, belong to a retired tracker and are history only. The autotune-key work was the pivot target should this project's gate fail; **the gate passed, so it is no longer a fallback** — it is simply separate work that stays separate, on the reasoning in the decision record.

**The deliverable is the write-up, not the repository.** A fourth impressive repo nobody reads converts to nothing. Publication is part of the definition of done, not an epilogue, and the write-up is published at https://capataina.dev/blaze/.
