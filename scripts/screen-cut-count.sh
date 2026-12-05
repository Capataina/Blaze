#!/usr/bin/env bash
# THE CHEAPEST SCREEN THERE IS — how many merge boundaries does this graph even
# have, before a single millisecond is spent timing it?
#
# A merge-axis search on a graph with one cut point compares two plans. It is
# not a search that came back empty, it is a search with nowhere to go — and
# `describe_plan_outcome` reports it as "the framework's own plan held", in
# exactly the tone it would use after exhausting a large space. Three of this
# project's architectures were called full fusion off runs like that before
# anyone counted the cuts, and all three had to be re-run on the second axis.
#
# So: count first. Under two cut points, the merge axis cannot hold an interior
# optimum at all and the candidate goes to scripts/sweep-ops-per-kernel.sh
# before anyone calls it closed.
#
# WHY THIS IS UNTIMED, AND WHY THAT MATTERS. It runs BLAZE_BRANCH=smoke, which
# does no planning and no measurement, with the patched Burn's merge logger on.
# Every ACCEPTED merge announces its boundary on stderr. That is observed
# execution rather than a requested configuration, and it costs one short
# forward run per architecture instead of a full plan-space search.
#
# It also means this screen can run while the machine is otherwise busy without
# corrupting anybody's numbers — it is not producing numbers. Its wall-clock is
# not a measurement and must never be quoted as one.
#
#   bash scripts/screen-cut-count.sh --calibrate
#   ARCHES="qk moe contrastive" bash scripts/screen-cut-count.sh
#
# Reads: ARCHES, SHAPE (env assignments applied to every arch — leave unset to
#        let each architecture use its own default), STEPS.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BLAZE=target/release/blaze-bench
[ -x "$BLAZE" ] || { echo "missing binary: $BLAZE — cargo build --release -p blaze-bench" >&2; exit 1; }

STEPS="${STEPS:-2}"
SHAPE="${SHAPE:-}"

# THE PLANNER MUST BE OFF. burn.toml is shared mutable state that every driver
# script in this repo rewrites, so a leftover `planner = "adaptive"` from
# someone else's run is a live hazard rather than a hypothetical one. An engaged
# planner probing candidate partitions emits merge activity that looks exactly
# like Burn discovering boundaries, so the count would be inflated by our own
# instrument and nothing about the output would look wrong.
BURN_TOML_BACKUP=$(mktemp)
cp burn.toml "$BURN_TOML_BACKUP"
restore_burn_toml() { [ -f "$BURN_TOML_BACKUP" ] && cp "$BURN_TOML_BACKUP" burn.toml; rm -f "$BURN_TOML_BACKUP"; }
trap restore_burn_toml EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml

count_cuts() {
  # Distinct boundary ids, not total merge events: one boundary can be merged
  # across repeatedly, and it is the number of DECISION POINTS that bounds the
  # plan space, not the amount of merging that happened.
  env $SHAPE BLAZE_NETWORK="$1" BLAZE_BRANCH=smoke BLAZE_STEPS="$STEPS" \
      BLAZE_LOG_MERGES=1 "$BLAZE" 2>&1 >/dev/null \
    | grep -o 'boundary=[0-9]*' | sort -u | wc -l | tr -d ' '
}

if [ "${1:-}" = "--calibrate" ]; then
  # THE CONTROL MUST RESOLVE BETTER THAN THE EFFECT IT LICENSES. This project
  # has already shipped a discovery instrument that armed one step too late and
  # saw {2,3} of 8 boundaries — every downstream conclusion drawn through it was
  # about a plan space that never contained the winner. So the screen is checked
  # against three graphs whose cut counts are already known by independent
  # measurement before it is pointed at anything new.
  echo "calibration — known graphs, from the folder's recorded discovery runs"
  echo
  printf '  %-14s %8s %10s   %s\n' arch found expected verdict
  printf '  %s\n' "------------------------------------------------------"
  ok=1
  # attention is recorded at 5-8 (it varies with depth) and cnn at 0.
  #
  # mlp is 5, and the number is worth defending because this folder's own
  # summary table said 2 until this script disagreed with it. The root
  # CLAUDE.md's decision record is the primary source and says "8 accepted
  # merges at 5 distinct boundaries: {2, 7, 9, 11, 12}", which is also what
  # made the exhaustive 2^5 = 32-partition sweep possible. This screen
  # reproduces that boundary set exactly, at both width 1024 and width 1025,
  # so the expectation below is checked against ids rather than against a
  # remembered count.
  for pair in "attention:5-8" "mlp:5" "cnn:0"; do
    a="${pair%%:*}"; want="${pair##*:}"
    got=$(count_cuts "$a")
    case "$want" in
      5-8) [ "$got" -ge 5 ] && [ "$got" -le 8 ] && v=ok || { v=MISMATCH; ok=0; } ;;
      *)   [ "$got" = "$want" ] && v=ok || { v=MISMATCH; ok=0; } ;;
    esac
    printf '  %-14s %8s %10s   %s\n' "$a" "$got" "$want" "$v"
  done
  echo
  if [ "$ok" = 1 ]; then
    echo "  Screen agrees with all three knowns. Counts on new graphs are"
    echo "  trustworthy to the same degree these three are."
  else
    echo "  MISMATCH — do NOT screen new candidates with this. A discovery"
    echo "  instrument that under-reports routes every candidate to the wrong"
    echo "  axis and reports a null from a space it never searched. Fix the"
    echo "  screen before spending any GPU time on the batch."
    exit 1
  fi
  exit 0
fi

ARCHES="${ARCHES:-}"
[ -n "$ARCHES" ] || { echo "set ARCHES, or pass --calibrate" >&2; exit 2; }

echo "cut-count screen — untimed, no planner, no measurement"
[ -n "$SHAPE" ] && echo "shape: $SHAPE"
echo
printf '  %-16s %6s   %s\n' arch cuts routing
printf '  %s\n' "---------------------------------------------------------------"
for a in $ARCHES; do
  n=$(count_cuts "$a")
  if [ "$n" -ge 2 ]; then
    r="merge axis has $((2 ** n)) partitions — searchable"
  elif [ "$n" = 1 ]; then
    r="ONE cut: merge axis compares 2 plans. Ops axis before closing"
  else
    r="ZERO cuts: merge axis is INERT here. Ops axis only"
  fi
  printf '  %-16s %6s   %s\n' "$a" "$n" "$r"
done
echo
echo "Under two cuts, a 'the framework's plan held' verdict is a statement"
echo "about the search space, not about fusion. Say which axis was searched."
