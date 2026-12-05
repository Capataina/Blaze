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

# Format check scoped strictly to Blaze's own crates (never vendor/burn-blaze).
fmt-check:
    @cargo fmt --check -p blaze-core -p blaze-burn -p blaze-workloads -p blaze-bench
    @cargo fmt --check --manifest-path crates/blaze-baseline/Cargo.toml

fmt:
    @cargo fmt -p blaze-core -p blaze-burn -p blaze-workloads -p blaze-bench
    @cargo fmt --manifest-path crates/blaze-baseline/Cargo.toml

# Full verification gate for patched-Burn workspace crates.
verify:
    @cargo test --workspace --quiet
    @cargo clippy --workspace --all-targets -- -D warnings
    @just fmt-check

# Verify the pristine burn-stock control binary compiles cleanly with zero warnings.
verify-baseline:
    @cargo test --manifest-path crates/blaze-baseline/Cargo.toml --quiet
    @cargo clippy --manifest-path crates/blaze-baseline/Cargo.toml --all-targets -- -D warnings

# Verify CPU-only build (proves Linux GitHub Actions CI readiness without Metal).
verify-cpu:
    @cargo test -p blaze-core -p blaze-burn --quiet
    @cargo check -p blaze-workloads -p blaze-bench --no-default-features --features cpu
    @cargo check --manifest-path crates/blaze-baseline/Cargo.toml --no-default-features --features cpu

build:
    @cargo build --workspace --release
    @cargo build --release --manifest-path crates/blaze-baseline/Cargo.toml
