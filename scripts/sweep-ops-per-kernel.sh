#!/usr/bin/env bash
# THE SECOND AXIS — how big may one fused kernel get?
#
# The merge veto controls which blocks JOIN. It cannot subdivide a single
# block, because what goes inside a block is decided by the fuser's own
# operation acceptance. That leaves a whole axis unsearched, and on some
# workloads it is the ONLY axis with anything in it: the CNN accepts zero
# merges and the elementwise chain exposes one, so a merge-axis sweep on either
# is searching a space of two.
#
# `BLAZE_MAX_OPS_PER_KERNEL` closes a fuser once it has accepted N operations,
# which is the axis the register-pressure mechanism actually lives on — every
# extra fused op extends the lifetime of temporaries and partial sums until
# values spill.
#
# WHY THIS IS A SCRIPT AND NOT A BRANCH. The cap is read from the environment
# ONCE per process (`ensure_loaded` in the patch), so it cannot be swept inside
# a run the way a veto mask can. One process per cap is forced, and the moment
# a comparison crosses processes it has to be alternated: measuring cap 2 ten
# times and then cap 4 ten times measures the cooling curve, which is the trap
# this project recorded before it had a planner.
#
# READBACK IS SEPARATE FROM TIMING, and that is not tidiness. Turning Burn's
# fusion logger on inside a timed region moved a median from 0.4886 ms to
# 0.6828 ms and took the band from 8.5% to 22.5%. So the structural readback —
# proof that a cap changed the plan at all — runs first, in its own processes,
# and the timing loop runs with everything quiet.
#
# A cap that does not change the discovered structure is reported as INERT and
# its timings mean nothing. That check exists because this project has three
# times timed two plans that were secretly the same plan, and every one of them
# produced a tidy number with a tight band rather than an error.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ARCH="${ARCH:-se}"
CAPS="${CAPS:-0 2 4 8 16}"          # 0 means uncapped — the control
ROUNDS="${ROUNDS:-3}"
SHAPE="${SHAPE:-BLAZE_WIDTH=32 BLAZE_DEPTH=4 BLAZE_CHANNELS=32}"

OUT="${OUT:-results/raw/opsaxis}"
mkdir -p "$OUT"
RAW="$OUT/${ARCH}_raw.txt"; : > "$RAW"

BURN_TOML_BACKUP=$(mktemp)
cp burn.toml "$BURN_TOML_BACKUP"
restore_burn_toml() { [ -f "$BURN_TOML_BACKUP" ] && cp "$BURN_TOML_BACKUP" burn.toml; rm -f "$BURN_TOML_BACKUP"; }
trap restore_burn_toml EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

BLAZE=target/release/blaze-bench
[ -x "$BLAZE" ] || { echo "missing binary: $BLAZE" >&2; exit 1; }

# This branch never wants the adaptive planner: the cap is the independent
# variable, and a planner switching partitions underneath it would be a second
# one moving at the same time.
printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml

echo "ops-per-kernel axis — arch=$ARCH  caps=[$CAPS]  rounds=$ROUNDS"
echo "shape: $SHAPE"
echo

# ---- pass 1: structure, untimed -------------------------------------------
# `single` reports the cut points it DISCOVERED by instrumenting a real run,
# which is observed execution rather than a requested configuration. If two
# caps discover the same structure and produce the same medians, the cap did
# not reach this workload.
echo "--- structural readback (untimed) ---"
for cap in $CAPS; do
  line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_BRANCH=single \
         BLAZE_MAX_OPS_PER_KERNEL="$cap" "$BLAZE" 2>/dev/null \
         | grep -E '^  space' | tr -s ' ')
  printf 'cap=%-4s %s\n' "$cap" "${line:-<no space line — run failed>}"
  echo "STRUCT cap=$cap $line" >> "$RAW"
done
echo

# ---- pass 2: timing, alternated -------------------------------------------
# Round-robin over caps within each round, and reverse the order on alternate
# rounds so no cap permanently owns the cold slot at the start of a round.
echo "--- timing (alternated) ---"
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 0 ]; then order=$(echo $CAPS | tr ' ' '\n' | tail -r | tr '\n' ' ')
  else order="$CAPS"; fi
  for cap in $order; do
    line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_BRANCH=forced BLAZE_PLAN=full \
           BLAZE_MAX_OPS_PER_KERNEL="$cap" BLAZE_QUIET=1 "$BLAZE" 2>/dev/null \
           | grep '^RESULT')
    echo "cap=$cap round=$r $line" >> "$RAW"
    printf '  round %s cap %-4s %s\n' "$r" "$cap" "$(echo "$line" | sed 's/^RESULT //')"
  done
done
echo

# ---- report: median of medians per cap ------------------------------------
# Median across rounds rather than mean: one round landing in a thermal dip
# should not move the answer, and with a handful of rounds the extremes are
# exactly what is unstable.
echo "--- median of per-round medians ---"
# Deliberately POSIX awk: no multidimensional arrays and no `asorti`, both of
# which are gawk extensions absent from the awk macOS ships. The first version
# of this reporter used both, ran the whole sweep, and then threw a syntax
# error with every measurement already taken and nothing printed.
awk '
  /^cap=/ {
    split($1, a, "="); cap = a[2] + 0
    for (i = 1; i <= NF; i++) if ($i ~ /^median_ms=/) {
      split($i, m, "="); n[cap]++; v[cap SUBSEP n[cap]] = m[2] + 0
      if (!(cap in seen)) { seen[cap] = 1; caps[++ncaps] = cap }
    }
  }
  END {
    for (c = 1; c <= ncaps; c++) {
      cap = caps[c]; k = n[cap]
      for (i = 1; i < k; i++) for (j = i+1; j <= k; j++)
        if (v[cap SUBSEP i] > v[cap SUBSEP j]) { t = v[cap SUBSEP i]; v[cap SUBSEP i] = v[cap SUBSEP j]; v[cap SUBSEP j] = t }
      med[cap] = (k % 2) ? v[cap SUBSEP (k+1)/2] : (v[cap SUBSEP k/2] + v[cap SUBSEP (k/2+1)]) / 2
      if (cap == 0) base = med[cap]
    }
    for (i = 1; i < ncaps; i++) for (j = i+1; j <= ncaps; j++)
      if (caps[i] > caps[j]) { t = caps[i]; caps[i] = caps[j]; caps[j] = t }
    printf "  %-8s %12s %12s\n", "cap", "median_ms", "vs uncapped"
    for (i = 1; i <= ncaps; i++) {
      cap = caps[i]
      if (base > 0) printf "  %-8s %12.3f %11.2f%%\n", (cap == 0 ? "none" : cap), med[cap], (med[cap] - base) / base * 100
      else          printf "  %-8s %12.3f %12s\n", (cap == 0 ? "none" : cap), med[cap], "n/a"
    }
    print ""
    print "  A cap whose median sits inside the per-run band, AND whose structural"
    print "  readback matched the uncapped run, did not reach this workload. Report"
    print "  it as inert rather than as a null result — they are different claims."
    print ""
    print "  NOTE the readback is a WEAK confirm on this axis. Cut points are merge"
    print "  boundaries, so they report what the OTHER axis did; a cap changes what"
    print "  goes INSIDE a block and can leave the cut count untouched while still"
    print "  reaching the workload. A consistent per-round ordering of the medians"
    print "  is the evidence that carries here, not the structural line."
  }
' "$RAW"

echo
echo "raw: $RAW"
