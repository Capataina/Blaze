# `blaze-workloads` — Shared Forward & Training Workload Catalog

All 16 forward-only fusion topologies (including `llama_mini` and `unet_tiny`) and 12 real training workloads (with MNIST and tiny-Shakespeare datasets, LR schedules, declarative `clap` CLI arguments, and `serde_json` JSONL trace writing).

## Why This Crate Exists

Both `blaze-bench` (patched `vendor/burn-blaze`) and `blaze-baseline` (pristine `vendor/burn-stock`) depend on `blaze-workloads`, routing its pinned `burn` dependency through Cargo `[patch]` in their respective lockfiles. That guarantees patched and pristine arms execute the exact same operation graphs, data order, and training loop by construction.

## Module Map

- `src/lib.rs` — re-exports `burn` and provides `default_device()` across `metal` (default) and `cpu` (`burn/flex`, for Linux CI).
- `src/forward/` — `Architecture` enum, `ForwardWorkload` trait, `WorkloadConfig`, `build_forward_workloads.rs`, and 16 flat single-file topology definitions (`define_*.rs`).
- `src/training/`:
  - `parse_training_cli_args.rs` — declarative `clap` derive flags and cross-flag validation.
  - `load_training_datasets.rs` — deterministic MNIST and tiny-Shakespeare loaders (`DeterministicSampler`).
  - `schedule_learning_rate.rs` — fixed, cosine-with-warmup, and step-decay schedules.
  - `write_jsonl_training_trace.rs` — typed `serde_json` JSONL writer (`NaN`/`±inf` → `null`).
  - `run_two_phase_training_loop.rs` — Phase A (fee/warmup) → Phase B (timed steady-state window) + `TrainingObserver` seam.
  - `models/` — `define_vision_classifiers.rs`, `define_sequence_models.rs`, `define_branching_models.rs`.
  - `adapters/` — `TrainableWorkload` trait, `adapt_image_workloads.rs`, `adapt_text_workloads.rs`.

## Invariants

- **Zero Blaze/patch imports:** Nothing here may depend on `blaze-core`, `blaze-burn`, or `burn-fusion`, because `blaze-baseline` compiles this crate against pristine upstream Burn.
- **Deterministic probes:** `probe()` runs `model.valid()` on a plain non-autodiff device so `Dropout` and `BatchNorm` take deterministic inference paths.

## Verification

```bash
cargo test -p blaze-workloads
cargo test -p blaze-workloads --no-default-features --features cpu
```
