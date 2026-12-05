# `scripts/` — Setup, Benchmark Drivers & Result Rollup

Outer-loop orchestration scripts for reconstructing vendored Burn checkouts, running cross-process comparisons, and rebuilding `results/all-runs-rollup.csv`.

## Scripts

- `setup-burn.sh` — clones pristine `vendor/burn-stock` at `2c06be35` and builds `vendor/burn-blaze` with `patches/burn.patch` applied. Refuses to continue if `burn-stock` has local modifications.
- `run-real-workloads.sh` — runs the 3-arm real training protocol (`stock_full`, `stock_none`, `blaze_adaptive`) across architectures (`--smoke` or `--full`).
- `compare-patch-overhead.sh` — prices `patches/burn.patch` when adaptive planning is disabled (`blaze-baseline` vs. `blaze-bench`).
- `compare-adaptive-against-stock.sh` — head-to-head live adaptive forward loop against both stock Burn settings.
- `measure-crossover.sh`, `measure-fusion-worth.sh`, `sweep-batch-size.sh`, `sweep-ops-per-kernel.sh`, `screen-cut-count.sh` — targeted forward-bench sweeps.
- `rebuild-results-rollup.py` — transcribes all committed `.jsonl` run headers/summaries into `results/all-runs-rollup.csv` (`uv run scripts/rebuild-results-rollup.py`).
- `check_cross_arm_agreement.py` — verifies loss/accuracy trajectory parity across `stock_full`, `stock_none`, and `blaze_adaptive` traces (`uv run scripts/check_cross_arm_agreement.py`).
- `tests/test_analysis_scripts.py` — `unittest` suite verifying cross-arm agreement (matching, diverging, `null` loss, disjoint steps) and `rebuild-results-rollup.py` (`results/raw/` exclusion) via `just test-scripts`.

## Invariants

- **Restore `burn.toml` on exit:** Every script that edits `burn.toml` snapshots the original to a temporary file and restores it via `trap ... EXIT` and disables on-disk plan caching (`cache = "off"`) during timed cold-selection benchmarks.
- **No machine-specific scratch paths:** Output defaults to `results/raw/` (gitignored) or an explicit `OUT` override.
