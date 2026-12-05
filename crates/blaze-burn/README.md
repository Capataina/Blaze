# `blaze-burn` — Burn Runtime Adapter & Live Terminal Tracer

The sole crate bridging `blaze-core` and patched Burn (`burn-fusion` + `burn-std`). Users opt in through `burn.toml` without changing model or training-loop code.

## Configuration (`burn.toml`)

```toml
[fusion]
planner = "adaptive"     # default: "static" (zero-op stock Burn)
trace = "terminal"       # default when adaptive: "terminal" | "lines" | "off"
```

- `trace = "terminal"` renders an inline Homebrew-style ANSI `KERNEL MAP` candidate board on interactive TTYs (`stderr`), updating in place without touching the alternate screen, and automatically degrades to plain append-only lines when piped or when `NO_COLOR` / `TERM=dumb` is set.
- `trace = "lines"` always emits plain append-only lines (safe alongside loops printing to `stdout` on every step).

## Module Map

- `src/lib.rs` — `engage_if_configured()`, `adaptive_requested()`, `configured_trace_mode()`, public re-exports.
- `src/define_planner_state.rs` — `PlannerStatus`, `EquivalenceState`, `VerificationOutcome`, `AdaptivePlanner` struct, and tuning constants.
- `src/schedule_live_selection.rs` — `Discovering → Warming → Sampling → Settled` state machine, pilot cull, rotated passes, early/final settle, greedy rounds, and drift re-open.
- `src/verify_settled_plan.rs` — `verify_settled_choice()`, `VerificationEpisode` panic guard, and reference-plan replay.
- `src/install_burn_plan_hook.rs` — process-global `PLANNER` lock, `Fusion::sync` hook registration, and status accessors.
- `src/render_live_terminal_trace.rs` — zero-dependency inline ANSI board (`KERNEL MAP`, progress bars, break-even footer) and plain-line fallback.

## Invariants

- **Never break a training run:** Every error, panic inside a probe, or rejected equivalence check falls back permanently to Burn's default greedy fusion.
- **Zero timing contamination:** Terminal repaints run strictly at phase, pass, or candidate-switch boundaries — never inside timed GPU intervals and never on background threads.
- **Lock released across probes:** `verify_settled_choice()` always drops the `PLANNER` mutex before invoking caller probes (`verifying = true` makes the sync hook a no-op).

## Verification

```bash
cargo test -p blaze-burn
cargo clippy -p blaze-burn --all-targets -- -D warnings
```
