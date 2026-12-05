# `blaze-core` — Zero-Dependency Fusion Planner Engine

Framework-agnostic decision procedure for adaptive kernel-fusion planning. Everything Burn-specific sits behind [`WorkloadRunner`](src/lib.rs), so every planner invariant unit-tests deterministically without a GPU.

## Module Map

- `src/lib.rs` — `WorkloadRunner` trait, `SelectionBudget`, `select_best_plan()`, and `break_even()`.
- `src/enumerate_partition_space.rs` — `CutPoint`, `PlanControl`, `Candidate`, exhaustive (`<= 10` cuts) and greedy forward-round enumeration.
- `src/confirm_plan_changed.rs` — `PlanSignature` (`fused_blocks`, `unfused_ops`, `accepted_merges`) deduplicating candidates before timing.
- `src/verify_plan_equivalence.rs` — `OutputFingerprint` and `EquivalenceVerdict` (hard gate on predictions + relative tolerance on summaries).
- `src/summarise_timing_samples.rs` — `TimingSamples` median, p5–p95 noise band, IQR, and significance comparison.
- `src/measure_candidate_plans.rs` — pilot-derived warmup/sample counts and rotated interleaved timing.
- `src/select_winning_plan.rs` — noise-band-gated selection producing `SelectionReport`.
- `src/track_selection_drift.rs` — `DriftTracker` exponential-backoff re-check scheduling and ordering checks.
- `src/describe_plan_outcome.rs` — aligned human-readable report and horizon projections.
- `src/guard/` — `ValidityContract`, `WorkloadShape`, `DeviceIdentity`, `BreakReason`, and `check()` (wired live by `blaze-burn/src/persist_plan_cache.rs` for `.blaze/plans.json`).
- `tests/` — `verify_selection_invariants.rs` (`proptest`) and `verify_selection_pipeline.rs` (end-to-end `confirm → verify → measure → select` invariants).

## Invariants

- **Zero runtime dependencies:** `[dependencies]` in `Cargo.toml` stays empty (`proptest` lives strictly in `[dev-dependencies]`).
- **Prove distinctness before timing:** Two candidates that compile to identical `PlanSignature`s are never compared as separate plans.
- **Correctness outranks speed:** Any non-finite value or flipped per-row argmax prediction rejects a candidate regardless of latency.

## Verification

```bash
cargo test -p blaze-core
cargo clippy -p blaze-core --all-targets -- -D warnings
```
