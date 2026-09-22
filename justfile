# The uniform entry point. `just test` means the same thing in every repository
# on this machine, which is the whole point of this file — a run command
# re-derived per project is the cost the convention removes.

# Show what is available.
default:
    @just --list

# Failures expanded, passes as a count. cargo --quiet prints one character per
# test, then the full output of anything that failed, then the summary line.
test:
    @cargo test --workspace --quiet

# Everything cargo prints, for when a passing test's own output is the question.
test-verbose:
    @cargo test --workspace

# Every test, including the ones after the first failure.
test-all:
    @cargo test --workspace --quiet --no-fail-fast

# The checks a commit should pass: tests, clippy, formatting.
verify:
    @cargo test --workspace --quiet
    @cargo clippy --workspace --all-targets -- -D warnings
    @cargo fmt --all --check

build:
    @cargo build --workspace --release
