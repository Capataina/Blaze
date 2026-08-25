# Blaze — folder memory

**Blaze: Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution.**

A standalone research repository testing whether GPU fusion plans should be **measured on the target device** rather than chosen by a static cost model, built against Burn/CubeCL in Rust on Apple Silicon.

`README.md` is the canonical design document — the problem, the science, the measurement protocol, the full system design. **This file does not repeat it.** This file carries current state, the decision record, what is verified versus assumed, the traps, and what happens next.

> [!important] Git is initialised, and the decision record has handed over
> Version control now exists, with `aab4554` (2026-08-23) as the first commit. The exit condition the earlier version of this callout named has fired, so the arrangement has changed. (No commit count is given here on purpose: this callout carried one, it was stale within a day, and the invariant below is what the reader actually needs — `git log --oneline` is the count.)
>
> **The decision record below is history, preserved rather than extended.** It carries the reasoning from before git existed and from the sessions that seeded it, and it stays because the commit log cannot reach back past its own first commit. **New reasoning goes in commit bodies**, which is where every decision made after `aab4554` already lives — the six planner defects, the vendor split, the generation counter, the N=1200 table. Read `git log --format=full` for anything dated after this file's newest record entry.
>
> The rest of this file — current state, the ledger, the traps, next actions — is maintained forward as normal, and the map plus the ledger are the two things that rot fastest.

---

## Current state — 2026-08-25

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
                        confirm gate still open (Next actions item 2), and
                        the equivalence rejection branch still never fired on
                        hardware because no measured plan diverges. Recorded
                        boundaries of the claim, not defects in it
```

**The deliverable is unchanged and is still outstanding**: the public face of this work is the research write-up on the owner's personal website, which is why `blaze-gui` froze at 1.0.0 as a reference implementation rather than becoming the thing people are pointed at. The write-up row below is the one row still at zero.

**THE V1 GATE IS PASSED, AND THE LIVE PATH NOW WINS ON IT.** Two separate results, a day apart, and the second is the one that makes a product claim:

- **The gate (2026-08-23).** An intermediate fusion partition is the global optimum on an attention stack — faster than fusing everything *and* faster than fusing nothing, reproduced, at 7–17× the noise band, computing bit-identical numbers. Measured on the bench, which is the controlled instrument.
- **The product claim (2026-08-24, commit `65f1b00`).** The *runtime* planner now finds that intermediate on live training steps and beats stock Burn's **best** setting — the lucky correct guess — by 1.5% at N=1200 with the entire selection fee charged, 51.730 s against 52.510 s, widening every step after. Against the A/B a user actually runs to learn the right setting, Blaze wins all four workloads by 52–92%.

Both tables live in the decision record and are not duplicated here; the record entry owns them.

### The founding result matrix

Four architectures × two control axes. Every cell measured with the same protocol on Apple M5, Burn `0.22.0-pre.2` @ `2c06be35`.

**This is the founding argument, not the current membership.** The 4/4/4 sweep of 2026-08-24 measured four more architectures and three more shapes; `crates/blaze-bench/CLAUDE.md` owns that classification table and its provenance. Nothing below was revised by it — the sweep extended the set rather than correcting it, and the two rows it could not fill are named in Next actions.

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

```
research and design    ██████████  done
source re-verified     ██████████  done, against pinned SHA
blaze-bench            ██████████  built, EIGHT workloads, exhaustive plan spaces
gate experiment (v1)   ██████████  PASSED — intermediate optimum on attention
the system (v2)        █████████░  blaze-core + blaze-burn + blaze-baseline built and
                                   running; the live path selects, settles, wins, and
                                   since 2026-08-24 PROVES ITS WINNER EQUIVALENT before
                                   keeping it (task 27), with the two plans observed to
                                   differ rather than assumed to. Three things keep this
                                   off full: the gate verifies the WINNER where the bench
                                   verifies every candidate, its rejection branch has
                                   never fired on hardware, and selection still times
                                   candidates without first confirming they differ —
                                   the confirm gate blaze-core enforces for the bench.
                                   Plus the parked mlp anomaly. The 4/4/4 sweep ran and
                                   the GUI is built — both moved to their own rows
the 4/4/4 sweep        ███████░░░  RUN 2026-08-24 (forward). Full fusion is over-full at
                                   six members; no-fusion and intermediate hold one
                                   architecture each. Both reduce-then-broadcast leads
                                   are spent. See Next actions item 4
the training-regime    ██████████  COMPLETE 2026-08-25. The 27-run protocol, the class
class hunt                         screens, and rounds 2 through 7b. THE CLASS MAP IS
                                   COMPLETE AT ONE ARCHITECTURE PER CLASS, which is the
                                   owner's contingency rule, satisfied on the last
                                   candidate of the last round:
                                     intermediate  moe (STRONGEST, 13.2% past the best
                                                   setting a stock user can choose) ·
                                                   attn@257 · attn@258
                                     no fusion     lstm_char — the class's ONLY witness
                                                   under a backward pass
                                     full          mlp family · attn@260/384/516 · cnn ·
                                                   contrastive · gpt_mini endpoints
                                     ties          gemm · resnet_mini
                                   THE EARLIER "NO-FUSION CLASS IS EMPTY" HEADLINE IS
                                   SUPERSEDED IN PART, and the finding has two halves
                                   that must travel together. Half one still holds: all
                                   six forward-only no-fusion members defect under
                                   training. Half two falsifies the emptiness: training
                                   produces its OWN no-fusion winner, on a recurrent
                                   family the forward screens never flagged — lstm_char
                                   measures no fusion 22% faster than full on the stock
                                   screens, and the planner found and verified that
                                   choice live across 134 boundaries, twice. The class
                                   MOVED rather than emptied.
                                   The equivalence gate has now reached VERIFIED under
                                   autodiff on attn@257, attn@258, moe and lstm_char,
                                   with the plans proven distinct in each. It returned
                                   INCONCLUSIVE twice — cnn r1, and gpt_mini, where
                                   dropout means a plan chosen on the training graph
                                   need not alter the inference graph the probe runs.
                                   Fired and verified are not the same event and
                                   results/CLAUDE.md keeps them apart. Evidence in
                                   results/; class map in blaze-bench's own file
the GUI simulator      ████████░░  BUILT AND RUNNING — shell and rail, the ignition
                                   flame ported cell-for-cell from the design lab, the
                                   landing page with its fusion-concept animations and
                                   diverging bars, the headline lane with lines that
                                   wobble inside their measured bands, a shared component
                                   layer carrying the mock's own vocabulary, the mock's
                                   own three typefaces bundled as assets (which closed
                                   the crate's largest recorded fidelity gap: headings
                                   the design sets bold had been rendering light), and
                                   three windowless instruments — a headless pilot, a
                                   layout report and an offscreen PNG capture. Zero Burn
                                   dependencies.
                                   FROZEN AT 1.0.0 (6f1cffa, 2026-08-25) as a reference
                                   implementation — the owner's call that day is that
                                   the public face of this work is the write-up on his
                                   personal website, NOT this app. It reached that
                                   freeze through a three-phase feedback campaign that
                                   closed at 0.3.0: ALL SIX PAGES ARE NOW BUILT (the
                                   four stubs are gone), the lane has a workload picker
                                   rather than being fixed to attention, the app answers
                                   the keyboard, time became a seekable coordinate, and
                                   the equivalence claim is drawn rather than glyphed.
                                   343 tests, exit 0, re-measured at 42c3218. The bar
                                   stays at ████████░░ rather than full because the
                                   freeze is a decision about scope, not a verdict on
                                   the result: whether it LOOKS right is a human
                                   judgement the owner has still not made, and no
                                   instrument in the crate can make it. Page-by-page
                                   state: crates/blaze-gui/CLAUDE.md
the write-up           ░░░░░░░░░░  not started — and it is the actual deliverable
cross-device (v3)      ░░░░░░░░░░  gated on v2
```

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
├─ README.md      Canonical design document: what Blaze is, the verified limitation in
│                 Burn's source, why runtime plan measurement may be affordable when
│                 schedule tuning is not, the v1/v2/v3 gate, the full measurement
│                 protocol, system design, repository plan, scope boundaries, prior art
├─ CLAUDE.md      This file — state, decision record, verified/assumed ledger, traps,
│                 next actions. Its decision record is pre-git history, preserved;
│                 reasoning after aab4554 lives in commit bodies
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

Directories from the README's planned layout are still created **when they hold something**. `results/` now holds something and appears in the tree above, as of 2026-08-25; `experiments/` still does not exist, because nothing has produced content for it.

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
| Timing numbers in the README's example tables | **Mixed, as of a re-read on 2026-08-24, and the README is not this file's to edit.** It now carries at least one real measured figure in prose (`README.md:180`, the 4.22% intermediate win), while at least one illustrative placeholder survives and is labelled as such (`README.md:615`, "tuning cost 220 ms — illustrative"). Treat an unlabelled README table figure as unverified until traced to this file, a commit body, or `crates/blaze-bench/CLAUDE.md`, which are the three provenance-carrying homes |

---

## Decision record

Chronological, because several of these reversed earlier positions. This is the git history until git exists.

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

## Rejected, with revival conditions

Keeping these so they are not re-argued in three months.

| Rejected | Why | What would revive it |
|---|---|---|
| Folding the autotune-key fix into Blaze | Different artefact, different risk profile; contorts scope | Nothing — decided and accepted 2026-08-23 |
| "Verified" in the project name | Implies formal methods the project does not do | An actual proof layer |
| Building the full `crates/` tree up front | Empty folders are not progress | Content that needs a home |
| ~~Starting with architecture rather than measurement~~ **RETIRED 2026-08-24** | The premise was unproven, so architecture-first risked months on a dead gap | Its revival condition — "gate passes" — has fired. The gate passed 2026-08-23 and v2's architecture was built immediately after, which is the decision working as designed rather than being overturned |
| Claiming novelty of measurement-based fusion selection | FusionStitching (2020) and others got there first | Nothing — the honest claim is the *setting*, not the technique |
| Claiming Blaze improves model accuracy | Fusion changes rounding, not mathematics; any gain is seed noise | Nothing. See the README's control-variable section |
| Upstream PR as part of this project | Acceptance risk the standalone framing exists to avoid | A maintainer explicitly inviting one, after the fact |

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

- **`README.md` is canonical for design.** This file is canonical for state and decisions. When they disagree about *what the project is*, the README wins; about *where it stands*, this file wins. Fix the disagreement rather than living with it.
- **Update this file in the same change that makes it stale.** Especially the verified/unverified ledger — promoting a row from unverified to verified is the single most valuable edit anyone will make here.
- **New reasoning goes in the commit body, not the decision record.** Git exists now, so the record is closed to new entries and preserved as pre-git history; a decision made today belongs in the message of the commit that lands it. What still gets edited here is everything else — state, the map, the ledger, the traps, next actions. The failure this prevents is one decision written in two places, drifting apart.
- **Every number gets its provenance.** Which machine, which Burn revision, which autotune level, how many samples, and the noise band it was measured against. A figure without those is not a measurement.
- **British English**, matching the rest of the portfolio.
- Blaze is a **standalone research repository**, not a Burn fork and not a Burn contribution. Keep the intellectual core visibly in `crates/`, and keep Burn-side changes to integration hooks.

---

## Next actions

**Both earlier lists are complete and are not repeated here.** The first session's five steps (Burn on Metal, plan readback, fused-vs-unfused, the noise band, a forced alternative plan) landed 2026-08-23; the Discord step was killed by decision. The second list — build the patched binary, prove the zero-mask invariant, sweep the veto space, record the gate — landed across `384be95` and `070744d`. The v2 build order (the cache-invalidation spike, the vendor split, blaze-core, blaze-bench as its consumer) landed across `d606c7d` through `5f62693`.

What genuinely remains, in dependency order:

```
1. ✓ DONE 2026-08-24 — THE EQUIVALENCE GATE ON THE LIVE PATH (task 27). The
   adapter now proves its winner equivalent before keeping it, and rejects a
   faster plan that changes predictions rather than warning about it. Verified
   on the live path: attention, 900 steps, settled step 506 on the
   intermediate, verdict bit-identical. The residual is not a gap but a
   design property worth remembering — the gate is caller-driven, so an
   application that supplies no probe is TOLD its choice is unverified rather
   than having one implied
2. THE CONFIRM GATE IS STILL MISSING FROM SELECTION — surfaced by an adversarial
   review of the equivalence gate, 2026-08-24, and it is the same defect class
   this project has hit three times. The VERIFICATION gate now observes that
   its two probes dispatched differently, so its verdict is about two plans
   rather than possibly one. SELECTION does not: it still times candidates
   without first proving they differ, so two secretly-identical candidates can
   be timed and the noise between them read as a difference. The 3σ threshold
   is what currently stands in for the observation, and a threshold is the
   weaker instrument — the stride veto produced four wins at ~1.2% exactly this
   way. blaze-core already owns confirm_plan_changed and the Burn patch already
   exports the tally; the work is to observe distinctness per candidate at the
   first switch and drop duplicates before they consume sampling windows
3. RESOLVE THE PARKED MLP ANOMALY — blaze's settled unfused rate on mlp1025
   reads ~85 ms/step marginal against stock's max_explorations=0 path at 97.7
   flat. A hard-disable avoiding config-path overhead is the hypothesis. Needs
   ALTERNATING runs before it is anything at all; block-measured, it is a
   thermal curve. Parked deliberately rather than claimed — it currently makes
   Blaze look better than it has earned
4. THE 4/4/4 ARCHITECTURE SWEEP — RUN 2026-08-24, and it filled ONE column.
   Full fusion now holds six members (chain, cnn, se, gn, dws, mlp@1024).
   No fusion holds one architecture (mlp@1025, clean at 14.1x its band);
   the mlp@2049 row is PROVISIONAL x6 — six runs agree on -4 to -5% and only
   one resolved it past its band, which now reads as a genuinely smaller
   effect than 1025's rather than as an unlucky instrument. Separately, the
   "parity" framing of that finding was FALSIFIED on 2026-08-24: the MLP
   tracks ALIGNMENT (mlp@1032, aligned and non-power-of-two, wants fusion
   like 1024), and attention is strongly width-sensitive by a mechanism
   alignment does NOT explain (attention@384 is divisible by 128 and still
   refuses fusion). crates/blaze-bench/CLAUDE.md owns the width sweep.
   Intermediate holds one (attention). Both reduce-then-broadcast leads the
   research packet named — squeeze-excitation and the GroupNorm tower —
   measured FULL FUSION on both axes, so those candidates are spent rather
   than pending, and a third graph built on the same mechanism is predicted
   to land the same way. The remaining gap needs a graph posing ALIGNMENT
   or A REDUCTION BETWEEN TWO MATMULS that is neither an MLP nor attention.
   Table, provenance and the cut-point finding that explains the
   falsifications: crates/blaze-bench/CLAUDE.md
   EVERY CELL ABOVE IS A PROPERTY OF THE FORWARD GRAPH, not of the
   architecture. The 2026-08-25 training-regime screen (item 6) found the
   forward-only no-fusion class RELOCATED rather than emptied under a backward
   pass — all six of its members defect, and a recurrent architecture the
   forward screens never flagged takes their place. So this matrix and the
   training-regime class map are two different measurements of two different
   graphs and are deliberately kept apart. Reconciling them into one table
   would delete the sign flip, which is the finding.
5. THE GUI SIMULATOR (blaze-gui, egui) — BUILT AND RUNNING as of 2026-08-24;
   the design entry in the decision record above is now a record of what was
   decided rather than a plan waiting to be executed. It renders bundled measured rates and never
   runs training, exactly as the pivot specified, and it reads the provenance
   the N=1200 table provides. A three-phase feedback campaign (bug fixes,
   foundations, features) took it to 0.3.0 on 2026-08-25, after which it FROZE
   AT 1.0.0 (6f1cffa) as a reference implementation — the owner's decision that
   the public face of this work is the write-up, not the app, so this item is
   closed rather than pending. TWO CLAIMS THIS
   ENTRY USED TO MAKE ARE NOW FALSE: the four styled stubs are gone — all six
   pages are built — and the lane is no longer fixed to attention, having
   gained a workload picker (5c08dc8). The app also answers the keyboard, and
   time became a coordinate you can seek. 341 tests pass, exit 0, re-run
   against cc5d22f. What remains is the genuinely honest half: no human has yet
   judged whether the result LOOKS right — the layout instrument can prove
   nothing collides and cannot prove anything is beautiful. The crate's own
   CLAUDE.md owns the page-by-page state and the test count
6. REAL TRAINING WORKLOADS (task 21) — BUILT AND SMOKED 2026-08-24, and it
   returned a result nobody predicted. Three real models train on real data
   with a backward pass: cnn and mlp@1025 on MNIST, an attention LM on
   tiny-Shakespeare. All nine smoke configurations run; the loss trajectory
   agrees across all three arms on all three architectures — identical to every
   digit the trace records except on the CNN, where the two arms sharing a
   fusion plan agree exactly and stock_none sits one unit in the seventh
   significant figure away, which is the f32 accumulation-order signature of
   running unfused. That is what proves the shared-by-source arrangement really
   does run one program twice.
   TWO RESULTS FROM TWO DIFFERENT RUNS, and the distinction matters because a
   67-second selection fee cannot fit inside a nine-configuration smoke that
   finished in 51 seconds. The BOUNDARY COUNTS are the smoke's, read off
   discovery, which completes within a few steps. THE KEPT-PLAN VERDICT is from
   longer single-arm runs, where the planner settles at steps 190-997 and
   reaches 93.8% and 99.6% accuracy on the two MNIST workloads.
   THE FINDING: on a real training step the runtime planner KEEPS BURN'S OWN
   PLAN on all three — attention's forward-only −4.22% intermediate and the
   MLP's −19% no-fusion win both fail to reproduce. The mechanism is visible in
   the boundary counts (see the verified ledger): the backward pass adds an
   order of magnitude more merge boundaries, so greedy round 1 now races ~100
   single cuts, each moving a step that is roughly three times bigger, and the
   3σ gate correctly refuses all of them. Whether that is dilution, a
   combination the greedy rounds cannot see, or a genuine absence of headroom
   on the full step is OPEN and is the next real question.
   THAT FINDING WAS THE SMOKE-ERA VERDICT AND IT NO LONGER HOLDS AS WRITTEN.
   The 27-run protocol and the class hunt ran on the night of 2026-08-25
   (12311d9, cc5d22f) and returned something more mixed: on the three default
   cells the planner does keep Burn's plan almost everywhere, but the CNN chose
   an intermediate in ONE of its three repeats, and once the shape axes were
   swept the planner found intermediates that BEAT BOTH ENDPOINTS on
   attention@257 and attention@258. The class map below supersedes the
   all-three-kept sentence; the dilution mechanism it describes is still the
   right explanation for the DEFAULT cells.
   ✓ THE EQUIVALENCE GATE HAS NOW FIRED UNDER AUTODIFF, closing the gap this
   entry used to name. attention@257 (round 3) settled on the same intermediate
   partition [0 1][2 3][rest] in all three repeats, verified bit-identical with
   the two plans PROVEN DISTINCT, at 33.35 ms/step against stock-none 35.07 and
   stock-full 36.32. attention@258 (round 4) settled at step 7077 on an
   intermediate at 26.04 against full 26.57 and none 27.31, also verified.
   Scope, because this project's rule is that a promoted row states what ran:
   as of rounds 6-7 this is no longer attention-only — the gate reached
   VERIFIED on moe and lstm_char too, and returned INCONCLUSIVE on gpt_mini.
   Still the WINNER only rather than every candidate. The REJECTION branch has
   still never fired on hardware, because no plan measured here diverges — that
   remains unexercised rather than passed. Item 2 above is likewise untouched.
   ✓ THE SCREEN RAN, AND THE CONTINGENCY RULE IS NOW SATISFIED (6b31823, then
   rounds 5-7). Under that rule the workloads are re-screened in the TRAINING
   regime until one-per-class holds, and one-per-class now holds.
   EVERY FORWARD-ONLY NO-FUSION MEMBER DEFECTED. Six of six —
   mlp@1025, mlp@1026, mlp@2049, attn@257, attn@258, attn@384 — are now either
   full-class or intermediate-class under training. attn@258 is the sharpest
   single cell: a forward NO-FUSION cell that measures full BEATING none under
   training (26.57 vs 27.31), with an intermediate then beating both. mlp@1026
   defects to full like its width siblings.
   ✓ THE CONTINGENCY RULE IS NOW SATISFIED, and the "no-fusion class came up
   empty" reading this paragraph used to carry is FALSIFIED. Rounds 5-7
   (8826258, 290c968, 996b422) took the hunt through five more shape variants,
   three new architectures, and four production models, and lstm_char — Burn's
   own two-layer LSTM with dropout and AdamW — occupies the no-fusion class:
   no fusion 22% faster than full on the stock screens (274.7/273.3 against
   352.9/351.8 ms/step, far outside 2.7-8.7% bands), with the planner finding
   that same answer live across 134 boundaries in both repeats, settling at
   2057/2047 and verified within rounding with the plans proven distinct.
   THE TWO HALVES MUST TRAVEL TOGETHER: the forward winners all defect, AND
   training produces its own no-fusion winner on a family the forward screens
   never flagged. Stating only the first is what produced the emptiness error.
   A count that is easy to get wrong: round 5's five shapes (mlp@513/1537/3073,
   attn@260/516) have NO forward-only counterpart, so they extend the full
   class rather than defecting from anything — the defection count is six. crates/blaze-bench/CLAUDE.md owns
   the training-regime class map; it is kept SEPARATE from the forward-only
   matrix on purpose, because the sign flip between the two regimes is the
   finding rather than a discrepancy to reconcile. `--width` and `--dim`
   expose the two axes the evidence matrix already swept forward-only, so
   mlp@2049, mlp@1024, attn@257 and attn@384 run through the SAME training
   workload rather than a second one; defaults stay at the measured cells
   (1025, 256) and a test asserts it. `--veto-boundaries` plus
   BLAZE_MAX_OPS_PER_KERNEL are the planner-blind-vs-headroom-absent
   separator, and both are VERIFIED to reach the training path structurally —
   counts move on all three architectures with no timing involved.
   USE --veto-boundaries, NOT --veto-mask. The mask shipped first and two
   adversarial reviews killed it as the separator: `should_veto_merge` tests
   `boundary < 64` before consulting the bitmask, while attention under a
   backward pass discovers 99 boundaries running out to position 197 — 57 of
   them unreachable by ANY mask. A mask sweep finding nothing is therefore
   indistinguishable from a winning cut out of range, which is the exact
   question the separator exists to answer. The patch's boundary-list control
   has no ceiling and its own doc comment already said so, having been built
   when the stride veto failed for the same reason. Every structural run's
   trace now carries `merge_boundaries_maskable` so the ceiling is observed
   rather than remembered.
   Caveat that must travel with ANY forced plan: cut positions are STREAM
   positions and do not map onto the forward-only ones under a backward pass,
   so a forced plan is an exploration tool, never a replay of a forward-only
   winner.
   ✓ THE 27-RUN PROTOCOL RAN on 2026-08-25 (12311d9) — 3 architectures x 3 arms
   x 3 repeats, 60 s windows, arm order alternated. Traces in
   results/real-workloads-2026-08-25/; results/CLAUDE.md reads them off. Two
   things in that block are worth carrying: the CNN is NOT stable across
   repeats (intermediate once, framework's plan twice, identical configuration
   — round order decided by noise, the effect already on record), and mlp r3
   NEVER SETTLED, hitting the 240 s cap mid-Sampling with a 12.20% window band
   against its siblings' 0.7%. That band is rotating candidates being measured
   as though one plan were running, and it is the run that made the fee caps
   env-overridable (45c2cdd, BLAZE_TRAIN_MAX_FEE_STEPS / _SECONDS, defaults
   unchanged). A summary carrying fee_is_lower_bound: true has no quotable
   window
7. THE WRITE-UP — the actual deliverable. Gated on nothing but the above
   being worth writing about, and it already is
```

**The sleeper that item 1 named is closed, and what replaced it is smaller.** The old one was real: the project had verified equivalence *on the instrument that was never going to ship* and left it unverified on the path a user runs, where a wrong-but-faster plan would have looked exactly like a win in every number in this file. That gate now exists and the live path's winner measured bit-identical. What remains is a reporting property rather than a hole — verification is caller-driven, so a probe that is never supplied yields an *unverified* choice, said in those words, and the bench always supplies one.

**The instrument question is settled twice over.** The bench's noise band on the residual MLP is ±0.22% within a run and ±0.5–0.7% across alternating rounds. The runtime path's separate resolution problem — it could not see attention's 4.22% — was closed on 2026-08-24 by gating on standard error rather than raw spread, and was six defects rather than an inherent limit.

### Restructure plan recorded, not executed: splitting `README.md`

**Why it is here and not done.** The mechanical survey flags `README.md` as its second split candidate — 40.7k characters, 2.0× one reading, 18 top-level sections at evenness 0.04. **A droid is barred from touching it.** The README is the human-owned outward face of the repository and sits outside every droid's write surface, root or nested. That boundary is the sole reason this is a plan; the threshold argument is genuinely arguable in both directions and is set out below so a later human decides on the evidence rather than on the survey's number.

**The counter-argument, stated first because it may well win.** The memory rule's own carve-out names a README as a document that stays whole however large it is — it is one continuous argument for one outside reader, and a reader arriving cold from a link wants one page, not a folder to navigate. Two of its sections are also load-bearing precisely because they sit next to each other: "When Blaze is the better choice — and when it is not" (7.3k, the largest) only works as positioning because the honest-losses half is immediately adjacent to the wins half. Splitting those apart would be a real regression, not a neutral reorganisation.

**The shape a split would take, if taken.** The natural seam is audience, not size — the document currently serves two readers in one scroll:

```
README.md                 the outward face: what Blaze is, how to use it,
                          when it wins and when it loses, reproduction.
                          Sections: Contents, What Blaze is, Using Blaze,
                          When Blaze is the better choice, Scope boundaries
docs/ or the record       the inward argument: the verified limitation in
                          Burn's source, what Burn actually does today, why
                          nobody has done this, the gate, how the headroom
                          gets measured (6.4k), design of the full system,
                          repository layout
```

The second group is roughly 18k and duplicates ground this file and `crates/CLAUDE.md` already hold, which points at **consolidation before splitting**: check whether "What Burn actually does today" and "Why — the limitation, verified in Burn's source" restate the verified ledger above rather than citing it. If they do, the honest fix is a pointer, and the README shrinks without a split at all. That is the option worth costing first.

**The reference surface a later session must sweep** — enumerated 2026-08-24, and it is small, which is what makes this cheap whenever it happens:

```
this file          the map's README line; the operating manual's "README.md is
                   canonical for design"; the ledger row on README timing
                   numbers (which cites README.md:180 and README.md:615 by
                   line and would need re-measuring after any edit)
crates/*/Cargo.toml   blaze-burn's manifest comment cites "the README's
                   definition of done"; blaze-core's cites "the README's
                   75–85% Blaze / 15–25% Burn split"
crates/CLAUDE.md   and the other folder memories — grep for README before moving
                   anything, since sibling files are maintained concurrently
external           the README is the repository's public face and may already be
                   linked from Linear CAP-234 and the personal site's paper
                   section. Line-number citations into it are the fragile class
```

**What stopped it: the human-owned-file boundary.** Not the threshold, not the reference surface, and not an incomplete enumeration.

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

Everything still open now lives in Next actions above, which is the single queue.

---

## Place in the whole

Blaze sits in the systems-plus-ML corner of the portfolio, alongside the merged Burn A-FINE contribution (PR #4894) that established familiarity with this codebase, NeuroDrive's differential testing and numerical kernels, and the tModLoader profiler's instrumentation work.

It is tracked as **CAP-234** in the Linear Incubator. Its recorded status was Planning as of 2026-08-23 and has not been re-read since the gate passed — **check Linear rather than trusting this line**, because the project has moved a long way past planning and the card may not have moved with it.

Its sibling **CAP-235** holds the upstream autotune-key work, deliberately out of scope here. It was the pivot target should this project's gate fail; **the gate passed, so CAP-235 is no longer a fallback** — it is simply separate work that stays separate, on the reasoning in the decision record.

**The deliverable is the write-up, not the repository.** A fourth impressive repo nobody reads converts to nothing. Publication is part of the definition of done, not an epilogue.
