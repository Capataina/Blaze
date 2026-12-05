# Uniform repository entry points (`just --list`).

default:
    @just --list

# Workspace tests (excluding blaze-baseline, which carries its own burn-stock lockfile).
test:
    @cargo test --workspace --quiet

test-verbose:
    @cargo test --workspace

test-all:
    @cargo test --workspace --quiet --no-fail-fast

# Layer 3 real Apple Metal GPU E2E hardware tests (local Apple Silicon only).
test-gpu:
    @cargo test -p blaze-bench --test verify_metal_gpu_e2e -- --ignored --test-threads=1 --nocapture

# Python verification and rollup script tests.
test-scripts:
    @python3 -m unittest discover -s scripts/tests -v

# Format check scoped strictly to Blaze's own crates (never vendor/burn-blaze).
fmt-check:
    @cargo fmt --check -p blaze-core -p blaze-burn -p blaze-workloads -p blaze-bench
    @cargo fmt --check --manifest-path crates/blaze-baseline/Cargo.toml

fmt:
    @cargo fmt -p blaze-core -p blaze-burn -p blaze-workloads -p blaze-bench
    @cargo fmt --manifest-path crates/blaze-baseline/Cargo.toml

# Full local verification gate (Metal workspace + Burn patch control + Python scripts).
verify:
    @cargo test --workspace --quiet
    @cargo test --manifest-path vendor/burn-blaze/crates/burn-fusion/Cargo.toml --lib blaze_plan_control --quiet
    @cargo clippy --workspace --all-targets -- -D warnings
    @just fmt-check
    @just test-scripts

# Verify the pristine burn-stock control binary compiles cleanly with zero warnings.
verify-baseline:
    @cargo test --manifest-path crates/blaze-baseline/Cargo.toml --quiet
    @cargo clippy --manifest-path crates/blaze-baseline/Cargo.toml --all-targets -- -D warnings

# GPU-free CPU verification gate run by GitHub Actions CI on ubuntu-latest.
verify-cpu:
    @cargo test -p blaze-core -p blaze-burn --quiet
    @cargo test -p blaze-workloads -p blaze-bench --no-default-features --features cpu --quiet
    @cargo test --manifest-path vendor/burn-blaze/crates/burn-fusion/Cargo.toml --lib blaze_plan_control --quiet
    @cargo clippy -p blaze-core -p blaze-burn --all-targets -- -D warnings
    @cargo clippy -p blaze-workloads -p blaze-bench --no-default-features --features cpu --all-targets -- -D warnings
    @cargo check --manifest-path crates/blaze-baseline/Cargo.toml --no-default-features --features cpu
    @just fmt-check
    @just test-scripts

build:
    @cargo build --workspace --release
    @cargo build --release --manifest-path crates/blaze-baseline/Cargo.toml

# Generate vector figures from results/all-runs-rollup.csv and compile paper/blaze.pdf.
paper:
    @uv run paper/generate_figures.py
    @tectonic paper/blaze.tex
