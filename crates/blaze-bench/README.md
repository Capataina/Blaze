# `blaze-bench` — Experiment Runner CLI

Thin CLI binary driving `blaze-core`, `blaze-burn`, and `blaze-workloads` against patched Burn (`vendor/burn-blaze`).

## Subcommands

```bash
cargo run --release -p blaze-bench -- train moe --smoke
cargo run --release -p blaze-bench -- select
cargo run --release -p blaze-bench -- single attention
cargo run --release -p blaze-bench -- forced attention --plan full
cargo run --release -p blaze-bench -- adaptive attention --steps 400
cargo run --release -p blaze-bench -- smoke attention --steps 20
```

Legacy `--train <ARCH>` and `BLAZE_BRANCH` invocations remain supported for existing reproduction scripts.

## Module Map

- `src/main.rs` — `clap` CLI subcommands, forced-vs-adaptive conflict guard, and dispatch.
- `src/run_workload_through_burn.rs` — `BurnWorkloadRunner` implementing `blaze_core::WorkloadRunner`.
- `src/format_bench_terminal_output.rs` — compact ANSI formatting helpers.
- `src/experiments/`:
  - `run_offline_plan_selection.rs` — exhaustive/sampled selection and 7-architecture reproduction suite.
  - `observe_live_adaptive_runtime.rs` — forward-loop live adaptive observation.
  - `observe_adaptive_training.rs` — `AdaptivePlannerObserver` bridging the training loop to `blaze-burn`.
- `tests/`:
  - `verify_cli_and_trace_contract.rs` — Layer 2 CLI binary tests (`--help`, flag validation, legacy `--train`).
  - `verify_metal_gpu_e2e.rs` — Layer 3 real Apple Metal GPU hardware E2E tests (`just test-gpu`).

## Verification

```bash
just verify
just test-gpu
just verify-baseline
just verify-cpu
```
