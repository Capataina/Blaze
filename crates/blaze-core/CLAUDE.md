# blaze-core — the planner

The brain. Given a workload it enumerates the legal fusion partitions, proves each is genuinely distinct, checks each computes the same answer, times the survivors, and picks the fastest that clears the measurement noise.

Extracted from four shell scripts and a 468-line `main.rs` after v1 answered its gate question by hand.

## It depends on nothing

Not on Burn, not on `burn-ir`, not on anything. The plan called for depending on `burn-ir` alone to avoid a cycle with `burn-fusion`; writing it showed even that is unnecessary. Everything the planner needs from outside fits behind one `WorkloadRunner` trait the caller implements.

Three things that buys, and the second is why it matters most:

- The core cannot be broken by a framework refactor it never references — and Burn moves fast in exactly the fusion code this project touches.
- It is unit-testable against a fake runner with **no GPU**. 18 tests run in under a millisecond. Selection logic is precisely where a subtle bug is invisible, and this is the only way to test it without a device.
- The same planner could target a different framework by implementing one trait.

## The map

```
blaze-core/
├─ CLAUDE.md
├─ Cargo.toml                     no [dependencies]. Deliberately empty.
└─ src/
   ├─ lib.rs                      the WorkloadRunner trait, SelectionBudget,
   │                              the pipeline entry point, break-even
   ├─ enumerate_partition_space.rs cut points → every 2ⁿ clustering
   ├─ confirm_plan_changed.rs      POSITIVE proof a candidate differs
   ├─ verify_plan_equivalence.rs   fingerprints, tolerance, the exact argmax gate
   ├─ measure_candidate_plans.rs   the protocol — the one thing that must not drift
   ├─ summarise_timing_samples.rs  medians, robust bands, significance
   ├─ select_winning_plan.rs       argmin over survivors, band-gated
   ├─ describe_plan_outcome.rs     the report a human reads on every run
   ├─ track_selection_drift.rs     does the winner stay the winner?
   └─ guard/
      ├─ define_validity_contract.rs  what a choice depended on
      └─ check_contract_holds.rs      the cheap reuse test
```

## The pipeline, and why confirm precedes measure

```
enumerate ─▶ confirm ─▶ verify ─▶ measure ─▶ select ─▶ guard
```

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
- **Verification covers every candidate, not just the winner.** One extra forward pass each is negligible beside the timing samples, and it means a numerically broken plan can never win on speed and be discovered afterwards.
- **Predictions are compared exactly; only summary statistics get a tolerance.** Fusion legitimately changes rounding — measured, the unfused endpoint differs by 1.54e-7 relative, essentially f32 machine epsilon at 1.19e-7 — but rounding must never move an argmax.
- **A win must beat the *wider* of the two bands.** Using the challenger's own band would let a quiet run manufacture significance against a noisy baseline.
- **Inside the band is recorded as "unmeasured", never as a tie.** Three candidate wins at 1.81%, 1.55% and 1.20% looked real, were reported, and evaporated on reproduction.
- **Losers stay in the report with their reasons.** A planner that reports only its winner cannot distinguish "the space was searched and the baseline held" from "the search was broken".

## Traps

- **A control that changes nothing looks exactly like a control that changes something small.** This is the whole reason `confirm_plan_changed` exists. Never add a path that times a candidate without a signature check.
- **Rendering can hide a difference.** The first `render_clusters` emitted separators only *between* cut points, so a veto at the first one was invisible and two different plans displayed identically. Fixed by modelling `n` cut points as `n+1` segments; two regression tests pin it, including one asserting no two candidates in a full enumeration collide.
- **`WorkloadRunner::observe_plan` must report what executed, not what was requested.** Returning the candidate back would make the confirm gate vacuous while looking correct.
- **The unfused endpoint is not "veto every merge".** Vetoing every merge still leaves each block internally fused — measured, 262 fused blocks remained — so `PlanControl` carries a separate `DisableFusion` variant.

## Current state — 2026-08-24

Builds, 18 unit tests pass with no GPU. Driven end to end by `blaze-bench` against Burn on Metal; on the attention stack it independently rediscovered the hand-measured result — an intermediate plan refusing to merge at `b4`, bit-identical, faster than both endpoints — and correctly identified 18 of 33 candidates as duplicates.

## Planned work

- The runtime path: Burn calling into this crate during training via a registered `PlanSelector`, so `planner = "adaptive"` in `burn.toml` engages selection on live training steps.
- Drift is still unmeasured on a real training loop. Every number this project has produced is forward-only, with no backward pass and no optimiser.
- `SelectionReport` carries no serialisation. It is deliberately absent until something needs to read a report back; the terminal render is the current consumer.
