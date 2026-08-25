# blaze-core — the planner

The brain. Given a workload it enumerates the legal fusion partitions, proves each is genuinely distinct, checks each computes the same answer, times the survivors, and picks the fastest that clears the measurement noise.

Extracted from four shell scripts and a 468-line `main.rs` after v1 answered its gate question by hand.

## It depends on nothing

Not on Burn, not on `burn-ir`, not on anything. The plan called for depending on `burn-ir` alone to avoid a cycle with `burn-fusion`; writing it showed even that is unnecessary. Everything the planner needs from outside fits behind one `WorkloadRunner` trait the caller implements.

Three things that buys, and the second is why it matters most:

- The core cannot be broken by a framework refactor it never references — and Burn moves fast in exactly the fusion code this project touches.
- It is unit-testable against a fake runner with **no GPU**. 23 tests, all against fakes (counted as `#[test]` attributes across `src/`; 5f62693 records them passing). Selection logic is precisely where a subtle bug is invisible, and this is the only way to test it without a device.
- The same planner could target a different framework by implementing one trait.

## The map

```
blaze-core/
├─ CLAUDE.md
├─ Cargo.toml                     no [dependencies]. Deliberately empty.
└─ src/
   ├─ lib.rs                      the WorkloadRunner trait, SelectionBudget,
   │                              break-even, and `select_best_plan` — the
   │                              EXHAUSTIVE pipeline, the bench's entry point
   ├─ enumerate_partition_space.rs both enumerators: `enumerate` (every 2ⁿ
   │                              clustering, for the bench) and
   │                              `enumerate_forward_round` (linear greedy
   │                              rounds, what the runtime calls)
   ├─ confirm_plan_changed.rs      POSITIVE proof a candidate differs
   ├─ verify_plan_equivalence.rs   fingerprints, tolerance, the exact argmax gate
   ├─ measure_candidate_plans.rs   the protocol — the one thing that must not drift
   ├─ summarise_timing_samples.rs  medians, robust bands, significance
   ├─ select_winning_plan.rs       argmin over survivors, band-gated
   ├─ describe_plan_outcome.rs     the report a human reads on every run
   ├─ track_selection_drift.rs     does the winner stay the winner? The one
   │                              module besides the enumerator that the live
   │                              runtime path consumes
   └─ guard/                       WRITTEN AND TESTED, WIRED TO NOTHING — no
      │                            consumer imports it yet (see planned work)
      ├─ mod.rs                    the reuse economics: measuring is what makes
      │                            Blaze correct, not re-measuring is what makes
      │                            it affordable
      ├─ define_validity_contract.rs  what a choice depended on
      └─ check_contract_holds.rs      the cheap reuse test
```

## Two pipelines, and why confirm precedes measure

There is no longer one pipeline. The bench runs the full protocol offline; the runtime rides live training steps and can afford far less. Both are core's code, and the difference between them is a set of deliberate omissions rather than a second implementation.

```
the bench            `select_best_plan` in lib.rs — the whole protocol
  enumerate ─▶ confirm ─▶ verify ─▶ measure ─▶ select
  (exhaustive 2ⁿ)                                 │
                                                  └─▶ report

the runtime          blaze-burn's live-step driver
  enumerate_forward_round ─▶ (its own sampling, 3σ gate) ─▶ drift
  (greedy rounds)                                             │
                                                              └─▶ verify the
                                                                  WINNER only,
                                                                  via a caller
                                                                  probe (task 27)
```

**The runtime consumes three of core's surfaces** — `enumerate_partition_space::{enumerate_forward_round, Candidate, PlanControl}`, `track_selection_drift::DriftTracker`, and the verification types `{EquivalenceVerdict, OutputFingerprint, SelectionBudget}` (verified: `drive_selection_on_live_steps.rs:126-128` are the three `use blaze_core` lines in `blaze-burn/src`, re-read 2026-08-25 after an external review caught this paragraph claiming two). It does its own sampling and its own gate, because a planner inside somebody else's training loop cannot start a clock or run an extra pass. `guard/` is imported by neither path. The scope table below — confirm at reduced scope, verify winner-only — is the precise statement; an earlier version of this diagram said "NO confirm, NO verify" and predated task 27.

Nothing calls `guard` at the end of either path, which is why the arrow that used to point there has been removed rather than left as an aspiration.

**Confirmation of difference runs before timing, and that ordering is the single most important design decision in this crate.** Timing two identical things and reporting the gap is this project's defining failure mode. It has happened three times, and each time produced a plausible number rather than an error:

| Control | What it reported | What was actually happening |
|---|---|---|
| stride veto | four intermediate wins at ~1.2% | fused-block counts 262/264/264/264/264 — five "plans", one plan |
| `max_blocks = 1` | a distinct configuration | byte-identical partition, same `score=410, 3 ops` |
| in-process mask flip | four phases of timings | plan never changed; the cache was never invalidated |

None announced itself. Each had tidy numbers and tight bands, and two were nearly written up as findings. So `confirm_plan_changed` applies each candidate, runs it, and compares an **observed** plan signature — the accepted-merge multiset — against every candidate already seen. Matching signatures become duplicates and are never timed.

The duplicate rate is reported rather than hidden. "18 of 33 candidates collapsed" tells a reader to distrust a narrow result; showing only survivors does not.

## Invariants

- **The measurement protocol is a stable interface.** Numbers taken under a different protocol cannot be compared with numbers taken under this one, so `measure_candidate_plans` changes with the same care as a public API.
- **Verification covers every candidate, not just the winner.** One extra forward pass each is negligible beside the timing samples, and it means a numerically broken plan can never win on speed and be discovered afterwards. *This holds in `select_best_plan` and is currently violated by the runtime path — see the key finding above.*
- **Predictions are compared exactly; only summary statistics get a tolerance.** Fusion legitimately changes rounding — measured, the unfused endpoint differs by 1.54e-7 relative, essentially f32 machine epsilon at 1.19e-7 — but rounding must never move an argmax.
- **A win must beat the *wider* of the two bands.** Using the challenger's own band would let a quiet run manufacture significance against a noisy baseline.
- **Inside the band is recorded as "unmeasured", never as a tie.** Three candidate wins at 1.81%, 1.55% and 1.20% looked real, were reported, and evaporated on reproduction.
- **Losers stay in the report with their reasons.** A planner that reports only its winner cannot distinguish "the space was searched and the baseline held" from "the search was broken".

## Traps

- **A control that changes nothing looks exactly like a control that changes something small.** This is the whole reason `confirm_plan_changed` exists. Never add a path that times a candidate without a signature check.
- **Rendering can hide a difference.** The first `render_clusters` emitted separators only *between* cut points, so a veto at the first one was invisible and two different plans displayed identically. Fixed by modelling `n` cut points as `n+1` segments; two regression tests pin it, including one asserting no two candidates in a full enumeration collide.
- **`WorkloadRunner::observe_plan` must report what executed, not what was requested.** Returning the candidate back would make the confirm gate vacuous while looking correct.
- **The unfused endpoint is not "veto every merge".** Vetoing every merge still leaves each block internally fused — measured, 262 fused blocks remained — so `PlanControl` carries a separate `DisableFusion` variant.

## Key findings

### Exhaustive enumeration is a bench luxury the runtime cannot buy (5f62693)

Full-window discovery found **8 boundaries on attention**, and 2⁸ candidates left selection still running at step 3,000. Enumeration is exponential in cut points, so no realistic graph size is affordable on a live run. The measured comparison at five boundaries: 33 candidates exhaustive against **seven** for greedy forward rounds, and at zero or one boundary the two construct identical sets.

So the runtime always runs rounds — the reference, plus each single cut added to it, plus (round 1 only) the unfused endpoint; a round's winner seeds the next; selection ends when the reference holds. `enumerate_forward_round` at `enumerate_partition_space.rs:231` carries this, with two tests.

**The exhaustive path stays in core, and is not dead code.** The bench still calls `enumerate`. The two enumerators serve two different consumers with different budgets.

### The greedy miss is accepted and documented, not unknown

Forward rounds cannot find **a pair of cuts that only wins together** — where each cut alone does nothing and the combination wins. That is a real hole in the runtime's search, and it is accepted for one reason with evidence behind it: every winning set this project has measured is built from individually-winning cuts. On attention, *every* mask containing cut `b4` wins by ~4.2% and every mask without it does not — the effect is attributable to single cuts, not to interactions.

The bench's exhaustive space remains the instrument that would catch a workload where this is false. If one ever turns up, the runtime's enumerator is what needs revisiting, not this note.

### Six runtime defects, zero in this crate — the seam held (5f62693)

The runtime planner spent weeks unable to see the 4.22% intermediate the bench resolves at 5.3× signal-to-noise, and that was blamed on the nature of riding live steps. It was six specific defects, and **every one lived in the adapter's observation of Burn** — discovery armed after Burn's main exploration, a pilot comparing cold candidates against warm, a gate judging means by raw-sample spread.

Core was exonerated on the one real test of the boundary: the bench drives core's own protocol to the 4.22% result, and core's tests pass. That is the strongest evidence so far that the zero-dependency seam is drawn in the right place — the crate that knows nothing about Burn was not where Burn was being misread.

### The verification invariant holds in the bench and is bypassed at runtime

Stated plainly because it is a gap between what this crate asserts and what the shipped system does:

```
                        enumerate   confirm   verify   select
bench (select_best_plan)    ●          ●        ●        ●   every candidate
runtime (live steps)        ●          ◐        ●        ●   the WINNER only
```

**The `◐` is the honest mark and it is worth reading precisely.** The runtime confirms distinctness at the *verification gate* — a dispatch tally around each probe, so an unequal count is positive evidence the two plans executed differently — but **not before timing candidates during selection**. So the live path can still time two candidates that are secretly the same plan and read the noise between them as a difference, which is exactly what `confirm_plan_changed` exists to prevent and what the stride veto did. The settle gate's 3σ threshold is what currently stands in for it, and a threshold is a weaker instrument than an observation.

The invariant below — *verification covers every candidate, not just the winner* — is a property of `select_best_plan`, and the two paths satisfy the hard gate at different scopes for a reason worth stating rather than reading as a shortfall.

**The runtime verifies its winner, and only its winner** (task 27, closed 2026-08-24). The bench can afford a fingerprint per candidate because a candidate costs it one deliberate forward pass; the runtime's candidates are the application's own training steps, and probing each would mean interrupting a training loop once per candidate rather than once per selection. Verifying the winner is where the whole risk lives anyway: a rejected plan that was never going to be chosen costs nothing to have missed, and the plan that *is* chosen is the only one whose arithmetic reaches the user.

The gate itself lives in `blaze-burn`, because it needs a caller-supplied probe — the planner sits in a sync hook with no access to the model. What it reaches for here is `OutputFingerprint::compare_to`, unchanged: the doctrine is this crate's, and both paths share it.

## Current state — 2026-08-25

**Frozen at 1.0.0 with the rest of the workspace** (`6f1cffa`, 2026-08-25): the owner crossed the 1.0 line by name at the close of the measurement campaign, and what the version asserts for this crate is that the selection logic it exists to hold is complete and measured, not that nothing could be added. The one open task against it is stated below and in `blaze-burn`: selection still times candidates without first confirming they differ.

Builds, 23 unit tests pass with no GPU. Driven end to end by `blaze-bench` against Burn on Metal; on the attention stack it independently rediscovered the hand-measured result — an intermediate plan refusing to merge at `b4`, bit-identical, faster than both endpoints — and correctly identified 18 of 33 candidates as duplicates. The root `CLAUDE.md` owns every result number; this crate's own figures are the test count, that duplicate-collapse rate, and the tolerances in the invariants.

Both enumerators now ship. The live runtime path exists in `blaze-burn` and rides core's forward rounds, selecting attention's intermediate and mlp1025's no-fusion plan on live forward steps. **Under a real backward pass the answers move, and core's rounds found the new ones unaided**: intermediate on attention and `moe`, no fusion on `lstm_char`, full fusion kept where it genuinely wins — one architecture per class across ten, per `6f1cffa`. Note the trap that sits inside the older half of this paragraph: mlp1025's no-fusion win is a forward-only verdict and does *not* survive a backward pass. The root `CLAUDE.md` and `crates/blaze-bench/CLAUDE.md` keep the two regimes' class maps deliberately apart.

## Planned work

- **✓ DONE 2026-08-24 — the runtime verifies its winner.** Task 27. No code in this crate changed: `OutputFingerprint::compare_to` was already public and already carried the whole doctrine, so `blaze-burn` reached it directly and the gate is built out of what was here. That is the dependency-free design paying off in the direction it was meant to — a second consumer with a completely different execution model needed no new core surface. Live-path verdict on attention: bit-identical.
- **`guard/` is written, tested and wired to nothing.** No consumer imports `ValidityContract` or `check` (verified by grep across `blaze-bench/src` and `blaze-burn/src`). Until something stores a contract and re-checks it, every selection is re-taken from scratch, and the "selection pays for itself once" claim in `guard/mod.rs` is a design intention rather than a shipped behaviour.
- **✓ The forward-only bar is lifted — core now runs under a real training loop.** This bullet used to say that every workload driving core was forward-only, with no `backward`, no `Autodiff` backend and no optimiser anywhere in `blaze-bench/src`, `blaze-baseline/src` or `blaze-burn/src`. That was true when grepped on 2026-08-24 and **false since `f42a38f` the next day**: `blaze-bench/src/training/` now carries `Autodiff`-backed models with `.backward()` and AdamW, and the 27-run protocol of 2026-08-25 (`12311d9`) drove core's forward rounds on live training steps on three architectures, extended to ten across the night's class-hunt rounds (through `996b422`). The mechanism-agnostic half of the old bullet was right and is what made this cost no core change — core attributes elapsed time between hook firings to whichever candidate was active, so a backward pass and an optimiser step are measured without core knowing they exist. What the training runs then measured is a *drift* the forward passes never showed: thermal staircases inside a single window, which `results/CLAUDE.md` owns as a reading rule. The residue is narrower than the old bullet — `track_selection_drift.rs`'s own steady-state evidence is still forward-only, while the drift the training protocol reports comes from `blaze-bench/src/training/mod.rs`'s first-100-against-last-100 slices rather than from `DriftTracker`.
- `SelectionReport` carries no serialisation. It is deliberately absent until something needs to read a report back; the terminal render is the current consumer.
