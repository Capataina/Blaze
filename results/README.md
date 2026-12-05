# `results/` — Committed Raw Traces, Rollup CSV & Claims

Every published Blaze figure is traceable directly to a raw `.jsonl` trace in this directory.

## Layout

- `real-workloads-2026-08-25/` — 27 real-training traces (`cnn`, `mlp`, `attention` × 3 arms × 3 repeats) plus `raw.txt` and `stderr.log`.
- `night-block-2026-08-25/` — 115 additional traces spanning `moe`, `lstm_char`, `contrastive`, `gemm`, `gpt_mini`, `resnet_mini`, `autoencoder`, `attention@257/258/260`, and cap sweeps.
- `wave4-2026-12-05/` — 12 real-training traces (`llama_mini` and `unet_tiny` × 3 arms × 2 alternating repeats, 30 s windows).
- `all-runs-rollup.csv` — 154-row flat index regenerated exclusively by `uv run scripts/rebuild-results-rollup.py`.
- `takeover-claims.md` — derived crossover (`N*`) and long-horizon savings computed explicitly from committed medians.

## Invariants

- **Never hand-edit `all-runs-rollup.csv`:** Regenerate via `scripts/rebuild-results-rollup.py`, which transcribes each run's own pinned Burn revision and provenance from its `.jsonl` header.
- **Keep raw vs. derived separated:** Measured rates live in `.jsonl` + `all-runs-rollup.csv`; arithmetic projections live in `takeover-claims.md` and are labelled as derived.
- **Uncommitted scratch stays in `results/raw/`** (gitignored) until deliberately curated and committed.
