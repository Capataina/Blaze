#!/usr/bin/env bash
# Reconstruct both Burn checkouts from scratch.
#
# The vendored checkouts are build inputs, not source — they are gitignored, and
# the Burn-side work lives in `patches/burn.patch`, which IS tracked. Cloning
# Burn and gitignoring it without tracking the patch would leave the
# modifications saved nowhere: not reproducible by anyone else, and lost with
# the disk.
#
# This script is therefore the definition of done for reproducibility. A
# stranger clones Blaze, runs this, and has exactly the trees the measurements
# were taken on.
#
#     ./scripts/setup-burn.sh
#
# Two checkouts, not one, and they have different jobs:
#
#   burn-stock   PRISTINE at the pinned revision. The baseline. Never edited.
#                Used only to prove the patch is free when unused — if the
#                patch costs anything, then Blaze's own "Burn's pick" arm is
#                Burn-plus-overhead and every speedup is measured against a
#                handicapped opponent.
#
#   burn-blaze   the same revision with patches/burn.patch applied. Everything
#                else runs against this.
set -euo pipefail

REPO="https://github.com/tracel-ai/burn.git"
PIN="2c06be351006851d42fdb6df16b976f4a82d9747"   # 2026-08-21

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -f patches/burn.patch ]; then
  echo "patches/burn.patch is missing — it is the only durable copy of the" >&2
  echo "Burn-side work. Refusing to continue." >&2
  exit 1
fi

mkdir -p vendor

# ---------------------------------------------------------------- burn-stock
if [ -d vendor/burn-stock ]; then
  echo "vendor/burn-stock exists — leaving it alone"
else
  echo "cloning pristine burn-stock at ${PIN:0:8} …"
  # Full clone rather than shallow: the history is load-bearing. `git log -S`
  # over the fusion code is what replaced asking maintainers whether
  # plan-level measurement had been tried before.
  git clone -q "$REPO" vendor/burn-stock
  git -C vendor/burn-stock checkout -q "$PIN"
fi

# Refuse to proceed if the baseline is dirty. A modified "pristine" checkout
# silently stops being a baseline, and the resulting numbers look fine.
if [ -n "$(git -C vendor/burn-stock status --porcelain)" ]; then
  echo "vendor/burn-stock has local modifications — it is the BASELINE and" >&2
  echo "must stay pristine. Reset it before continuing." >&2
  exit 1
fi

# ---------------------------------------------------------------- burn-blaze
if [ -d vendor/burn-blaze ]; then
  if git -C vendor/burn-blaze diff --quiet "$PIN" 2>/dev/null; then
    echo "vendor/burn-blaze has no patch applied — applying patches/burn.patch …"
    git -C vendor/burn-blaze apply "$ROOT/patches/burn.patch"
  elif ! diff -q <(git -C vendor/burn-blaze diff "$PIN") "$ROOT/patches/burn.patch" >/dev/null 2>&1; then
    echo "vendor/burn-blaze differs from patches/burn.patch — resetting to ${PIN:0:8} and re-applying …"
    git -C vendor/burn-blaze reset --hard -q "$PIN"
    git -C vendor/burn-blaze clean -fd -q
    git -C vendor/burn-blaze apply "$ROOT/patches/burn.patch"
    git -C vendor/burn-blaze add -N crates/burn-fusion/src/blaze_plan_control.rs 2>/dev/null || true
  else
    echo "vendor/burn-blaze matches patches/burn.patch — up to date"
  fi
else
  echo "creating burn-blaze from the local clone …"
  # Cloning locally rather than re-fetching: same objects, no second download.
  git clone -q --no-hardlinks vendor/burn-stock vendor/burn-blaze
  git -C vendor/burn-blaze checkout -q "$PIN"
  echo "applying patches/burn.patch …"
  git -C vendor/burn-blaze apply "$ROOT/patches/burn.patch"
  git -C vendor/burn-blaze add -N crates/burn-fusion/src/blaze_plan_control.rs 2>/dev/null || true
fi

# ---------------------------------------------------------------- verify
echo
echo "burn-stock  $(git -C vendor/burn-stock rev-parse --short HEAD)  $(git -C vendor/burn-stock status --porcelain | wc -l | tr -d ' ') local changes (must be 0)"
echo "burn-blaze  $(git -C vendor/burn-blaze rev-parse --short HEAD)  $(git -C vendor/burn-blaze status --porcelain | wc -l | tr -d ' ') local changes (the patch)"
echo
echo "done."
